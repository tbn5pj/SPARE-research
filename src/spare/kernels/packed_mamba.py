"""Heterogeneous storage adapter for the unchanged scalar-head Mamba update.

No GDN compensation, Dense shadow, learned transform or online decomposition.
Only head-specific rank/offset addressing differs from the frozen uniform kernel.
"""
import torch
import triton as tr
import triton.language as tl
from .recurrence import native_softplus


@tr.jit
def _scan(X, B, C, DT, A, DB, D, State, Out, Ranks, Offsets,
          H:tl.constexpr,V:tl.constexpr,RMAX:tl.constexpr,TOTAL:tl.constexpr,
          T:tl.constexpr,BR:tl.constexpr,BV:tl.constexpr):
    h=tl.program_id(0); batch=tl.program_id(1); vb=tl.program_id(2)
    rr=tl.arange(0,BR); vv=vb*BV+tl.arange(0,BV)
    rank=tl.load(Ranks+h); offset=tl.load(Offsets+h)
    ix=batch.to(tl.int64)*TOTAL+offset+vv[:,None]*rank+rr[None,:]
    s=tl.load(State+ix,(vv[:,None]<V)&(rr[None,:]<rank),0)
    a=-tl.exp(tl.load(A+h)); db=tl.load(DB+h); d=tl.load(D+h)
    for token in range(T):
        dt=native_softplus(tl.load(DT+(batch*T+token)*H+h).to(tl.float32)+db)
        alpha=tl.exp(dt*a)
        b=tl.load(B+((batch*T+token)*H+h)*RMAX+rr,rr<rank,0).to(tl.float32)
        c=tl.load(C+((batch*T+token)*H+h)*RMAX+rr,rr<rank,0).to(tl.float32)
        x=tl.load(X+((batch*T+token)*H+h)*V+vv,vv<V,0).to(tl.float32)
        s=s*alpha+(dt*x[:,None])*b[None,:]
        y=tl.sum(s*c[None,:],1)+d*x
        tl.store(Out+((batch*T+token)*H+h)*V+vv,y,vv<V)
    tl.store(State+ix,s,(vv[:,None]<V)&(rr[None,:]<rank))


def scan(x,b,c,dt,module,cache):
    batch,time,heads,value=x.shape
    out=torch.empty_like(x)
    _scan[(heads,batch,tr.cdiv(value,16))](x,b,c,dt,module.A_log.float(),
        module.dt_bias.float(),module.D.float(),cache['state'],out,cache['rank'],
        cache['offset'],heads,value,cache['rmax'],cache['total_elements'],time,
        tr.next_power_of_2(cache['rmax']),16,num_warps=4,enable_fp_fusion=False)
    return out
