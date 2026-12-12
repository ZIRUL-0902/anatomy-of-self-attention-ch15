"""Exact theoretical counts. Matrix multiply uses two FLOPs per MAC."""
from numbers import Integral


def _positive(*dimensions):
    if any(isinstance(n,bool) or not isinstance(n,Integral) or n<=0 for n in dimensions):
        raise ValueError("Expected positive integer dimensions")
    return tuple(int(n) for n in dimensions)


def dense_pair_count(n_q,n_k):
    q,k=_positive(n_q,n_k)
    return q*k


def causal_pair_count(n):
    (n,)=_positive(n)
    return n*(n+1)//2


def sliding_window_pair_count(n,w):
    n,w=_positive(n,w)
    w=min(n,w)
    return n*w-w*(w-1)//2


def attention_core_flops(B,h_q,n_q,n_k,d_k,d_v):
    b,h,q,k,d,v=_positive(B,h_q,n_q,n_k,d_k,d_v)
    return 2*b*h*q*k*(d+v)


def projection_flops(B,n,D,h_q,h_kv,d_k,d_v):
    b,n,d,h,g,k,v=_positive(B,n,D,h_q,h_kv,d_k,d_v)
    return 2*b*n*d*(h+g)*(k+v)


def attention_matrix_bytes(B,h_q,n_q,n_k,bytes_per_element):
    b,h,q,k,s=_positive(B,h_q,n_q,n_k,bytes_per_element)
    return b*h*q*k*s


def kv_cache_bytes(N_L,B,n,h_kv,d_k,d_v,bytes_per_element):
    layers,b,n,h,k,v,s=_positive(N_L,B,n,h_kv,d_k,d_v,bytes_per_element)
    return layers*b*n*h*(k+v)*s


def attention_parameter_count(D,h_q,h_kv,d_k,d_v):
    d,h,g,k,v=_positive(D,h_q,h_kv,d_k,d_v)
    return d*(h+g)*(k+v)


def bytes_to_mib(size):
    if not isinstance(size,Integral) or isinstance(size,bool) or size<0:
        raise ValueError("Expected nonnegative integer bytes")
    return int(size)/2**20


def bytes_to_gib(size):
    return bytes_to_mib(size)/1024


def complexity_state(n=4096,batch=1,layers=32,h_q=32,h_kv=8,width=128,dtype="float16",window=128):
    n,batch,layers,h_q,h_kv,width,window=_positive(n,batch,layers,h_q,h_kv,width,window)
    if h_q%h_kv or dtype not in ("float32","float16","bfloat16","float64"):
        raise ValueError("KV head count must divide query heads and dtype must be supported")
    b={"float32":4,"float16":2,"bfloat16":2,"float64":8}[dtype]
    cache=kv_cache_bytes(layers,batch,n,h_kv,width,width,b)
    return dict(dense_pairs=dense_pair_count(n,n),causal_pairs=causal_pair_count(n),
        window_pairs=sliding_window_pair_count(n,window),core_flops=attention_core_flops(batch,h_q,n,n,width,width),
        projection_flops=projection_flops(batch,n,h_q*width,h_q,h_kv,width,width),
        attention_bytes=attention_matrix_bytes(batch,h_q,n,n,b),kv_cache_bytes=cache,
        kv_fraction_of_mha=h_kv/h_q,kv_reduction_factor=h_q/h_kv)

