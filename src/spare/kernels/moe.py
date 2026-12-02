"""GPU-only sorted grouped GEMMs for Granite's native top-10 experts.

No Python expert loop, no data-dependent CPU dispatch. Routing remains native
top-k+softmax. The reduction follows BF16 expert output/gate semantics.
"""
import torch
import triton as tr
import triton.language as tl

@tr.jit
def _grouped(X,W,Sorted,Counts,Cumulative,Y,ROUTES:tl.constexpr,E:tl.constexpr,
             NI:tl.constexpr,NO:tl.constexpr,TOPK:tl.constexpr,INPUT_GATHER:tl.constexpr,
             BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    block=tl.program_id(0); nb=tl.program_id(1)
    ee=tl.arange(0,tr.next_power_of_2(E))
    cum=tl.load(Cumulative+ee,ee<E,2147483647)
    expert=tl.sum((cum<=block).to(tl.int32),0)
    if expert<E:
        previous=tl.load(Cumulative+expert-1,expert>0,0)
        count=tl.load(Counts+expert)
        offset=tl.sum(tl.load(Counts+ee,ee<expert,0),0)
        rows=(block-previous)*BM+tl.arange(0,BM)
        nn=nb*BN+tl.arange(0,BN);kk=tl.arange(0,BK)
        if block<tl.load(Cumulative+E-1):
            if INPUT_GATHER:
                route=tl.load(Sorted+offset+rows,rows<count,0)
                source=route//TOPK
            else:source=offset+rows
            acc=tl.zeros((BM,BN),tl.float32)
            for kb in range(tr.cdiv(NI,BK)):
                ki=kb*BK+kk
                a=tl.load(X+source[:,None]*NI+ki[None,:],(rows[:,None]<count)&(ki[None,:]<NI),0)
                w=tl.load(W+(expert.to(tl.int64)*NO+nn[None,:])*NI+ki[:,None],(nn[None,:]<NO)&(ki[:,None]<NI),0)
                acc=tl.dot(a,w,acc)
            tl.store(Y+(offset+rows[:,None])*NO+nn[None,:],acc,(rows[:,None]<count)&(nn[None,:]<NO))

@tr.jit
def _activation(X,Y,R:tl.constexpr,M:tl.constexpr,BLOCK:tl.constexpr):
    ix=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    row=ix//M;col=ix%M
    a=tl.load(X+row*(M*2)+col,row<R,0).to(tl.float32)
    b=tl.load(X+row*(M*2)+M+col,row<R,0).to(tl.float32)
    # Native SiLU is cast to BF16 before the elementwise product.
    act=(a*tl.sigmoid(a)).to(X.dtype.element_ty).to(tl.float32)*b
    tl.store(Y+ix,act,row<R)

@tr.jit
def _scatter_reduce(X,Sorted,Gates,Y,ROUTES:tl.constexpr,DIM:tl.constexpr,TOPK:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0);cc=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    # Inverse route permutation is supplied as Sorted here.
    result=tl.zeros((BLOCK,),tl.float32)
    for j in tl.static_range(TOPK):
        sortedrow=tl.load(Sorted+row*TOPK+j)
        x=tl.load(X+sortedrow*DIM+cc,cc<DIM,0).to(tl.float32)
        g=tl.load(Gates+row*TOPK+j).to(tl.float32)
        result+=(x*g).to(X.dtype.element_ty).to(tl.float32)
    tl.store(Y+row*DIM+cc,result,cc<DIM)

def grouped(x,w,sorted_routes,counts,cumulative,topk,gather):
    routes=sorted_routes.numel();experts,no,ni=w.shape
    y=torch.empty((routes,no),device=x.device,dtype=x.dtype)
    blocks=tr.cdiv(routes,16)+experts
    _grouped[(blocks,tr.cdiv(no,64))](x,w,sorted_routes,counts,cumulative,y,routes,experts,ni,no,topk,gather,16,64,64,num_warps=4)
    return y

def fused_moe(x,module):
    shape=x.shape;flat=x.reshape(-1,shape[-1]);topk=module.router.top_k
    logits=module.router.layer(flat).float()
    values,experts=logits.topk(topk,dim=-1)
    gates=values.softmax(-1).to(x.dtype).contiguous()
    ids=experts.flatten()
    sorted_routes=torch.argsort(ids,stable=True)
    # scatter_add has a known static output size, unlike bincount's dynamic path.
    counts=torch.zeros((module.router.num_experts,),device=x.device,dtype=torch.int32)
    counts.scatter_add_(0,ids,torch.ones_like(ids,dtype=torch.int32))
    observer=getattr(module,'routing_observer',None)
    if observer is not None:observer(counts)
    cumulative=torch.cumsum((counts+15)//16,0).to(torch.int32)
    hidden=grouped(flat,module.input_linear.weight,sorted_routes,counts,cumulative,topk,True)
    width=hidden.shape[-1]//2
    act=torch.empty((hidden.shape[0],width),device=x.device,dtype=x.dtype)
    _activation[(tr.cdiv(act.numel(),256),)](hidden,act,hidden.shape[0],width,256)
    out=grouped(act,module.output_linear.weight,sorted_routes,counts,cumulative,topk,False)
    inverse=torch.empty_like(sorted_routes)
    inverse.scatter_(0,sorted_routes,torch.arange(sorted_routes.numel(),device=x.device))
    y=torch.empty_like(flat)
    _scatter_reduce[(flat.shape[0],tr.cdiv(flat.shape[-1],256))](out,inverse,gates,y,sorted_routes.numel(),flat.shape[-1],topk,256)
    return y.view(shape)
