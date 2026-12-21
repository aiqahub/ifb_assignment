"""FP16 forward baseline: FA2 recurrence, FA1-style ablation, base-2 softmax.
Inputs: finite contiguous [B,H,N,D] self-attention tensors with equal lengths.
"""
import torch
import triton
import triton.language as tl
from .reference import validate

@triton.jit
def _kernel(Q,K,V,O,LSE,N:tl.constexpr,D:tl.constexpr,
            CAUSAL:tl.constexpr,NORM_EACH:tl.constexpr,SKIP:tl.constexpr,
            BM:tl.constexpr,BN:tl.constexpr,STORE_LSE:tl.constexpr):
    pid=tl.program_id(0)
    bh=tl.program_id(1)
    base=bh*N*D
    r=pid*BM+tl.arange(0,BM)
    c=tl.arange(0,BN)
    d=tl.arange(0,D)
    q=tl.load(Q+base+r[:,None]*D+d[None,:],mask=r[:,None]<N,other=0)
    m=tl.full((BM,),-float("inf"),tl.float32)
    l=tl.zeros((BM,),tl.float32)
    acc=tl.zeros((BM,D),tl.float32)
    end=N
    if CAUSAL and SKIP:
        end=tl.minimum(N,(pid+1)*BM)
    for start in range(0,end,BN):
        j=start+c
        k=tl.load(K+base+j[:,None]*D+d[None,:],mask=j[:,None]<N,other=0)
        v=tl.load(V+base+j[:,None]*D+d[None,:],mask=j[:,None]<N,other=0)
        s=tl.dot(q,tl.trans(k))*(D**-0.5*1.4426950408889634)
        mask=j[None,:]<N
        if CAUSAL:
            mask=mask & (r[:,None]>=j[None,:])
        s=tl.where(mask,s,-float("inf"))
        mn=tl.maximum(m,tl.max(s,axis=1))
        alpha=tl.exp2(m-mn)
        p=tl.exp2(s-mn[:,None])
        old=alpha*l
        ln=old+tl.sum(p,axis=1)
        if NORM_EACH:
            acc=tl.dot(p.to(tl.float16),v,acc*old[:,None])/ln[:,None]
        else:
            acc=tl.dot(p.to(tl.float16),v,acc*alpha[:,None])
        m=mn
        l=ln
    if not NORM_EACH:
        acc=acc/l[:,None]
    tl.store(O+base+r[:,None]*D+d[None,:],acc,mask=r[:,None]<N)
    if STORE_LSE:
        tl.store(LSE+bh*N+r,(m+tl.log2(l))*0.6931471805599453,mask=r<N)


@torch.no_grad() # Disable autograd for the forward pass meaning we don't need to compute gradients for this operation.
# Call the triton kernel with the appropriate parameters and handle the output
def flash_attention(q,k,v,causal=False,return_lse=False,
                    normalize_each=False,skip_future=True,bm=32,bn=32,
                    num_warps=4,num_stages=2):
    
    validate(q,k,v)
    if not q.is_cuda or q.dtype != torch.float16:
        raise ValueError("Baseline requires CUDA FP16 tensors.")
    if not all(x.is_contiguous() for x in (q,k,v)):
        raise ValueError("Baseline requires contiguous tensors.")
    b,h,n,d=q.shape
    if d not in (32,64,128) or bm not in (16,32,64,128) or bn not in (16,32,64,128):
        raise ValueError("Unsupported head dimension or tile size.")
    o=torch.empty_like(q)
    lse=torch.empty((b,h,n),device=q.device,dtype=torch.float32) if return_lse else None
    with torch.cuda.device(q.device):
        _kernel[(triton.cdiv(n,bm),b*h)](
            q,k,v,o,lse,n,d,causal,normalize_each,skip_future,bm,bn,return_lse,
            num_warps=num_warps,num_stages=num_stages
        )
    return (o,lse) if return_lse else o


def flash_attention_tuned(q,k,v,causal=False,return_lse=False):
    """FA2 forward with offline shape/device-specific configuration selection."""
    from .configs import select_config
    return flash_attention(q,k,v,causal=causal,return_lse=return_lse,
                           **select_config(q,causal,return_lse))

