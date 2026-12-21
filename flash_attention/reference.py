"""Independent dense reference and tiled CPU/GPU mathematical oracle."""
import torch

# The purpose of the `validate` function in this code snippet is to ensure that the input tensors `q`, `k`, and `v` meet certain criteria before they are used in attention computations. Specifically, it checks that:
# 1. The tensors have the same shape and are 4-dimensional ([B, H, N, D]).
# 2. None of the dimensions are zero (to avoid empty tensors).
# 3. The tensors are on the same device and have the same data type.
# 4. The data type of the tensors is one of the supported floating-point types (float16, bfloat16, torch.float32, or float64).
# 
# If any of these conditions are not met, the function raises a ValueError with an appropriate message. 
# This validation step is crucial for ensuring that the attention computations can be performed correctly 
# and efficiently without encountering runtime errors due to incompatible tensor shapes or types.    
def validate(q, k, v):
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("Expected equal [B,H,N,D] shapes.") # where B is the batch size, H is the number of attention heads, N is the sequence length, and D is the feature dimension.
    if any(x == 0 for x in q.shape):
        raise ValueError("Empty dimensions are not supported.")
    if q.device != k.device or q.device != v.device or q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("Inputs must share device and dtype.")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("Expected floating-point inputs.")

@torch.no_grad()
def dense_attention(q, k, v, causal=False, return_lse=False):
    validate(q,k,v)
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    a,b,c = (x.to(dtype) for x in (q,k,v))
    n,d = a.shape[-2:]
    s = (a @ b.transpose(-2,-1)) * d**-0.5
    if causal:
        i = torch.arange(n, device=q.device)
        s = s.masked_fill(i[:,None] < i[None,:], -torch.inf)
    out = torch.softmax(s,dim=-1) @ c
    return (out,torch.logsumexp(s,dim=-1)) if return_lse else out

@torch.no_grad()
def online_attention(q,k,v,causal=False,bm=32,bn=32,return_lse=False):
    """Query-stationary FA2 recurrence, float64 oracle for finite inputs."""
    validate(q,k,v)
    if min(bm,bn) <= 0:
        raise ValueError("Tile sizes must be positive.")
    q,k,v=(x.double() for x in (q,k,v))
    b,h,n,d=q.shape
    out=torch.empty_like(q)
    lse=torch.empty((b,h,n),device=q.device,dtype=q.dtype)
    for i in range(0,n,bm):
        r=torch.arange(i,min(i+bm,n),device=q.device)
        qi=q[:,:,r,:]
        m=torch.full(qi.shape[:-1],-torch.inf,device=q.device,dtype=q.dtype)
        l=torch.zeros_like(m)
        acc=torch.zeros_like(qi)
        end=min(i+bm,n) if causal else n
        for j in range(0,end,bn):
            c=torch.arange(j,min(j+bn,n),device=q.device)
            s=(qi @ k[:,:,c,:].transpose(-2,-1))*d**-0.5
            if causal:
                s=s.masked_fill(r[:,None]<c[None,:],-torch.inf)
            m_new=torch.maximum(m,s.max(dim=-1).values)
            alpha=torch.exp(m-m_new)
            p=torch.exp(s-m_new[...,None])
            l=alpha*l+p.sum(dim=-1)
            acc=acc*alpha[...,None]+p@v[:,:,c,:]
            m=m_new
        out[:,:,r,:]=acc/l[...,None]
        lse[:,:,r]=m+l.log()
    return (out,lse) if return_lse else out

