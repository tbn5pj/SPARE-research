"""Graph-safe single-token GQA without physically repeating the KV cache.

Two-pass split-K softmax with FP32 scores/accumulation, BF16 inputs/output.
All cache-position handling remains on GPU. Shared by every Granite method.
"""
import torch
import triton as tr
import triton.language as tl

@tr.jit
def _partial(Q,K,V,Position,Partial,LSE,HQ:tl.constexpr,HK:tl.constexpr,
             CAP:tl.constexpr,D:tl.constexpr,SPLITS:tl.constexpr,SCALE:tl.constexpr,
             BT:tl.constexpr,BD:tl.constexpr):
    b=tl.program_id(0);h=tl.program_id(1);s=tl.program_id(2)
    hk=h//(HQ//HK);dd=tl.arange(0,BD);tt=s*BT+tl.arange(0,BT)
    pos=tl.load(Position)
    q=tl.load(Q+(b*HQ+h)*D+dd,dd<D,0).to(tl.float32)
    k=tl.load(K+((b.to(tl.int64)*HK+hk)*CAP+tt[None,:])*D+dd[:,None],(dd[:,None]<D)&(tt[None,:]<CAP)&(tt[None,:]<=pos),0).to(tl.float32)
    scores=tl.sum(k*q[:,None],0)*SCALE
    valid=(tt<CAP)&(tt<=pos)
    scores=tl.where(valid,scores,-1.e30)
    maximum=tl.max(scores,0)
    weights=tl.exp(scores-maximum)*valid.to(tl.float32)
    denominator=tl.sum(weights,0)
    v=tl.load(V+((b.to(tl.int64)*HK+hk)*CAP+tt[:,None])*D+dd[None,:],(dd[None,:]<D)&(tt[:,None]<CAP)&(tt[:,None]<=pos),0).to(tl.float32)
    out=tl.sum(v*weights[:,None],0)/tl.maximum(denominator,1.e-30)
    tl.store(Partial+((b*HQ+h)*SPLITS+s)*D+dd,out,dd<D)
    tl.store(LSE+(b*HQ+h)*SPLITS+s,tl.where(denominator>0,maximum+tl.log(denominator),-1.e30))

@tr.jit
def _merge(Partial,LSE,Out,HQ:tl.constexpr,D:tl.constexpr,SPLITS:tl.constexpr,BS:tl.constexpr,BD:tl.constexpr):
    bh=tl.program_id(0);ss=tl.arange(0,BS);dd=tl.arange(0,BD)
    lse=tl.load(LSE+bh*SPLITS+ss,ss<SPLITS,-1.e30)
    weights=tl.exp(lse-tl.max(lse,0))*(ss<SPLITS).to(tl.float32)
    denom=tl.sum(weights,0)
    values=tl.load(Partial+(bh*SPLITS+ss[:,None])*D+dd[None,:],(ss[:,None]<SPLITS)&(dd[None,:]<D),0)
    out=tl.sum(values*weights[:,None],0)/denom
    tl.store(Out+bh*D+dd,out,dd<D)

def decode_attention(q,k,v,position,scale):
    b,hq,t,d=q.shape;hk=k.shape[1];cap=k.shape[2]
    assert t==1 and k.is_contiguous() and v.is_contiguous()
    q=q.contiguous();splits=tr.cdiv(cap,64)
    partial=torch.empty((b,hq,splits,d),device=q.device,dtype=torch.float32)
    lse=torch.empty((b,hq,splits),device=q.device,dtype=torch.float32)
    out=torch.empty((b,hq,1,d),device=q.device,dtype=q.dtype)
    _partial[(b,hq,splits)](q,k,v,position,partial,lse,hq,hk,cap,d,splits,scale,64,tr.next_power_of_2(d),num_warps=4)
    _merge[(b*hq,)](partial,lse,out,hq,d,splits,tr.next_power_of_2(splits),tr.next_power_of_2(d),num_warps=4)
    return out
