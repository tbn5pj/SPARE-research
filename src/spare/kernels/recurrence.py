"""Model-dimension-parametric compact recurrences. FP32 persistent arithmetic.

Original research implementation for this reproduction. No dependency on Pure GDN
dimensions. All persistent batch offsets are widened before multiplication.
"""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def native_softplus(x):
    # Native Torch/FLA threshold policy. Clamp the unselected exp branch as well
    # so an extreme input cannot overflow while evaluating a predicated select.
    return tl.where(x>20.,x,tl.log(1.+tl.exp(tl.minimum(x,20.))))


@tr.jit
def _finite_blocks(X,Counts,N:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0).to(tl.int64)*BLOCK+tl.arange(0,BLOCK)
    x=tl.load(X+i,i<N,0).to(tl.float32)
    bad=(x!=x)|(tl.abs(x)==float('inf'))
    tl.store(Counts+tl.program_id(0),tl.sum(bad.to(tl.int32),0))

def state_is_finite(x):
    """Streaming reduction: never allocate a state-sized validation temporary."""
    assert x.is_contiguous()
    with torch.cuda.device(x.device):
        counts=torch.empty((tr.cdiv(x.numel(),4096),),device=x.device,dtype=torch.int32)
        _finite_blocks[(counts.numel(),)](x,counts,x.numel(),4096)
        return bool(counts.sum()==0)


def dense_gdn_inplace(q,k,v,g,beta,state):
    """Native FLA kernel with stable in-place h0/ht, avoiding a Dense cache copy.

    Programs own disjoint value-column tiles. Input/output aliasing is safe:
    each program loads its complete old state before writing that same tile.
    Native arithmetic, normalization, scale and launch granularity are retained.
    """
    from fla.ops.gated_delta_rule.fused_recurrent import fused_recurrent_gated_delta_rule_fwd_kernel
    batch,t,h,kd=q.shape;vd=v.shape[-1]
    assert t==1
    out=torch.empty_like(v)
    fused_recurrent_gated_delta_rule_fwd_kernel[(tr.cdiv(vd,8)*batch*h,)](
        q=q,k=k,v=v,g=g,gk=None,gv=None,beta=beta,A_log=None,dt_bias=None,
        o=out,h0=state,ht=state,cu_seqlens=None,scale=kd**-.5,T=1,
        H=h,HV=h,K=kd,V=vd,BK=tr.next_power_of_2(kd),BV=8,
        IS_BETA_HEADWISE=True,USE_QK_L2NORM_IN_KERNEL=True,
        APPLY_BETA_SIGMOID=False,ALLOW_NEG_EIGVAL=False,STATE_V_FIRST=False,
        num_warps=1,num_stages=3)
    return out


@tr.jit
def _conv_step(X, W, Bias, History, Y, C:tl.constexpr, BIAS:tl.constexpr, BLOCK:tl.constexpr):
    b=tl.program_id(0); c=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    x=tl.load(X+b*C+c,c<C,0).to(tl.float32)
    h0=tl.load(History+(b*C+c)*3,c<C,0).to(tl.float32)
    h1=tl.load(History+(b*C+c)*3+1,c<C,0).to(tl.float32)
    h2=tl.load(History+(b*C+c)*3+2,c<C,0).to(tl.float32)
    y=h0*tl.load(W+c*4,c<C,0).to(tl.float32)+h1*tl.load(W+c*4+1,c<C,0).to(tl.float32)
    y+=h2*tl.load(W+c*4+2,c<C,0).to(tl.float32)+x*tl.load(W+c*4+3,c<C,0).to(tl.float32)
    if BIAS:y+=tl.load(Bias+c,c<C,0).to(tl.float32)
    y=y*tl.sigmoid(y)
    tl.store(Y+b*C+c,y,c<C)
    tl.store(History+(b*C+c)*3,h1,c<C)
    tl.store(History+(b*C+c)*3+1,h2,c<C)
    tl.store(History+(b*C+c)*3+2,x,c<C)

def conv_step(x, module, history):
    y=torch.empty_like(x)
    c=x.shape[-1]
    _conv_step[(x.shape[0],tr.cdiv(c,256))](x,module.weight,module.bias,history,y,c,module.bias is not None,256)
    return y


@tr.jit
def _conv_prefill(X,W,Bias,Y,C:tl.constexpr,T:tl.constexpr,BIAS:tl.constexpr,BLOCK:tl.constexpr):
    b=tl.program_id(0);t=tl.program_id(1);c=tl.program_id(2)*BLOCK+tl.arange(0,BLOCK)
    y=tl.full((BLOCK,),0.,tl.float32)
    for j in tl.static_range(4):
        x=tl.load(X+(b*T+t+j-3)*C+c,(c<C)&(t+j>=3),0).to(tl.float32)
        w=tl.load(W+c*4+j,c<C,0).to(tl.float32)
        y+=x*w
    if BIAS:y+=tl.load(Bias+c,c<C,0).to(tl.float32)
    y=y*tl.sigmoid(y)
    tl.store(Y+(b*T+t)*C+c,y,c<C)

def conv_prefill(x,module,history):
    b,t,c=x.shape
    y=torch.empty_like(x)
    _conv_prefill[(b,t,tr.cdiv(c,256))](x,module.weight,module.bias,y,c,t,module.bias is not None,256,enable_fp_fusion=False)
    history.copy_(torch.nn.functional.pad(x.transpose(1,2),(max(3-t,0),0))[:,:,-3:])
    return y


@tr.jit
def _project(Q,K,P,A,B,ALOG,DT,Ranks,Offsets,PQ,PK,G,Beta,
             H:tl.constexpr,KD:tl.constexpr,RMAX:tl.constexpr,T:tl.constexpr,TOTAL:tl.constexpr,
             COMPACT:tl.constexpr,NEG:tl.constexpr,BK:tl.constexpr,BR:tl.constexpr):
    h=tl.program_id(0); bt=tl.program_id(1)
    kk=tl.arange(0,BK);rr=tl.arange(0,BR)
    q=tl.load(Q+(bt*H+h)*KD+kk,kk<KD,0).to(tl.float32)
    k=tl.load(K+(bt*H+h)*KD+kk,kk<KD,0).to(tl.float32)
    q*=tl.rsqrt(tl.sum(q*q,0)+1.e-6)*(KD**-0.5)
    k*=tl.rsqrt(tl.sum(k*k,0)+1.e-6)
    off=tl.load(Offsets+h); rank=tl.load(Ranks+h)
    if COMPACT:
        p=tl.load(P+(h*KD+kk[:,None])*RMAX+rr[None,:],(kk[:,None]<KD)&(rr[None,:]<rank),0)
        pq=tl.sum(p*q[:,None],0);pk=tl.sum(p*k[:,None],0)
    else:
        pq=tl.load(Q+(bt*H+h)*KD+rr,rr<KD,0).to(tl.float32)
        pk=tl.load(K+(bt*H+h)*KD+rr,rr<KD,0).to(tl.float32)
        # Reuse the normalization factors computed on the complete native axis.
        rawq=tl.load(Q+(bt*H+h)*KD+kk,kk<KD,0).to(tl.float32)
        rawk=tl.load(K+(bt*H+h)*KD+kk,kk<KD,0).to(tl.float32)
        pq*=tl.rsqrt(tl.sum(rawq*rawq,0)+1.e-6)*(KD**-0.5)
        pk*=tl.rsqrt(tl.sum(rawk*rawk,0)+1.e-6)
    tl.store(PQ+bt*TOTAL+off+rr,pq,rr<rank)
    tl.store(PK+bt*TOTAL+off+rr,pk,rr<rank)
    aa=tl.load(A+bt*H+h).to(tl.float32)+tl.load(DT+h).to(tl.float32)
    gg=-tl.exp(tl.load(ALOG+h).to(tl.float32))*native_softplus(aa)
    bb=tl.sigmoid(tl.load(B+bt*H+h).to(tl.float32)).to(B.dtype.element_ty).to(tl.float32)
    if NEG:bb*=2.
    tl.store(G+bt*H+h,gg);tl.store(Beta+bt*H+h,bb)

def project(q,k,a,b,module,basis,ranks,offsets,total):
    batch,t,h,kd=q.shape
    rr=int(basis.shape[-1]) if basis is not None else kd
    pq=torch.empty((batch,t,total),device=q.device,dtype=torch.float32)
    pk=torch.empty_like(pq)
    g=torch.empty((batch,t,h),device=q.device,dtype=torch.float32);beta=torch.empty_like(g)
    _project[(h,batch*t)](q,k,basis,a,b,module.A_log,module.dt_bias,ranks,offsets,pq,pk,g,beta,
                         h,kd,rr,t,total,basis is not None,module.allow_neg_eigval,tr.next_power_of_2(kd),tr.next_power_of_2(rr),num_warps=4)
    return pq,pk,g,beta


@tr.jit
def _gdn_scan(Q,K,V,G,Beta,State,Out,Ranks,Offsets,H:tl.constexpr,VD:tl.constexpr,
              TOTAL:tl.constexpr,T:tl.constexpr,BR:tl.constexpr,BV:tl.constexpr,COMP:tl.constexpr):
    h=tl.program_id(0);b=tl.program_id(1);vb=tl.program_id(2)
    rr=tl.arange(0,BR);vv=vb*BV+tl.arange(0,BV)
    rank=tl.load(Ranks+h);off=tl.load(Offsets+h)
    ix=(b.to(tl.int64)*TOTAL+off+rr[:,None])*VD+vv[None,:]
    state=tl.load(State+ix,(rr[:,None]<rank)&(vv[None,:]<VD),0)
    for t in range(T):
        q=tl.load(Q+(b*T+t)*TOTAL+off+rr,rr<rank,0)
        k=tl.load(K+(b*T+t)*TOTAL+off+rr,rr<rank,0)
        alpha=tl.exp(tl.load(G+(b*T+t)*H+h))
        beta=tl.load(Beta+(b*T+t)*H+h)
        v=tl.load(V+((b*T+t)*H+h)*VD+vv,vv<VD,0).to(tl.float32)
        old=tl.sum(state*k[:,None],0)
        gain=tl.full((),1.,tl.float32)
        if COMP:gain=tl.minimum(1./tl.maximum(tl.sum(k*k,0),1.e-8),8.)
        delta=(v-alpha*old)*(beta*gain)
        state=alpha*state+k[:,None]*delta[None,:]
        out=tl.sum(state*q[:,None],0)
        tl.store(Out+((b*T+t)*H+h)*VD+vv,out,vv<VD)
    tl.store(State+ix,state,(rr[:,None]<rank)&(vv[None,:]<VD))

def gdn_scan(q,k,v,g,beta,state,ranks,offsets,rank_max,compensation):
    b,t,h,vd=v.shape
    out=torch.empty_like(v)
    _gdn_scan[(h,b,tr.cdiv(vd,16))](q,k,v,g,beta,state,out,ranks,offsets,h,vd,state.shape[1],t,
                                tr.next_power_of_2(rank_max),16,compensation,num_warps=4,enable_fp_fusion=False)
    return out


@tr.jit
def _mamba_scan(X,B,C,DT,ALOG,DTBIAS,D,State,Out,H:tl.constexpr,VD:tl.constexpr,
                R:tl.constexpr,T:tl.constexpr,NG:tl.constexpr,GROUPED:tl.constexpr,BR:tl.constexpr,BV:tl.constexpr):
    h=tl.program_id(0);batch=tl.program_id(1);vb=tl.program_id(2)
    rr=tl.arange(0,BR); vv=vb*BV+tl.arange(0,BV)
    idx=((batch.to(tl.int64)*H+h)*VD+vv[:,None])*R+rr[None,:]
    state=tl.load(State+idx,(vv[:,None]<VD)&(rr[None,:]<R),0)
    aa=-tl.exp(tl.load(ALOG+h)); db=tl.load(DTBIAS+h);dd=tl.load(D+h)
    for t in range(T):
        delta=tl.load(DT+(batch*T+t)*H+h).to(tl.float32)+db
        delta=native_softplus(delta)
        a=tl.exp(delta*aa)
        bh=h;nh=H
        if GROUPED:bh=h//(H//NG);nh=NG
        bb=tl.load(B+((batch*T+t)*nh+bh)*R+rr,rr<R,0).to(tl.float32)
        cc=tl.load(C+((batch*T+t)*nh+bh)*R+rr,rr<R,0).to(tl.float32)
        x=tl.load(X+((batch*T+t)*H+h)*VD+vv,vv<VD,0).to(tl.float32)
        state=state*a+(delta*x[:,None])*bb[None,:]
        y=tl.sum(state*cc[None,:],1)+dd*x
        tl.store(Out+((batch*T+t)*H+h)*VD+vv,y,vv<VD)
    tl.store(State+idx,state,(vv[:,None]<VD)&(rr[None,:]<R))

def mamba_scan(x,b,c,dt,module,state):
    batch,t,h,vd=x.shape;r=state.shape[-1]
    out=torch.empty_like(x)
    _mamba_scan[(h,batch,tr.cdiv(vd,16))](x,b,c,dt,module.A_log.float(),module.dt_bias.float(),module.D.float(),state,out,
                                     h,vd,r,t,module.n_groups,b.shape[2]==module.n_groups,tr.next_power_of_2(r),16,num_warps=4,enable_fp_fusion=False)
    return out
