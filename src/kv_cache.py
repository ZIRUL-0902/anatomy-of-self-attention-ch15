"""Inference KV storage and position-aware decoding."""
import torch
from .dense_attention import align_mask,check_qkv,dense_attention,position_ids


class KVCache:
    """Dynamic if capacity is omitted. Preallocated capacity stays private."""
    def __init__(self,batch,heads,key_dim,value_dim,*,dtype,device,capacity=None):
        dims=(batch,heads,key_dim,value_dim)
        if any(type(n) is not int or n<=0 for n in dims+(1 if capacity is None else capacity,)):
            raise ValueError("Invalid cache dimensions")
        self.dims=dims
        self.device=torch.device(device)
        self.dtype=dtype
        self.capacity=capacity
        self.length=0
        if capacity is not None:
            self._keys=torch.empty((batch,heads,capacity,key_dim),device=device,dtype=dtype)
            self._values=torch.empty((batch,heads,capacity,value_dim),device=device,dtype=dtype)
            self._positions=torch.empty(capacity,device=device,dtype=torch.long)
        else:
            self.reset()

    def reset(self):
        self.length=0
        if self.capacity is None:
            self._keys=self._values=self._positions=None

    def view(self):
        if not self.length:
            raise ValueError("Cache is empty")
        return (self._keys[:,:,:self.length],self._values[:,:,:self.length],
                self._positions[:self.length])

    @torch.inference_mode()
    def append(self,k,v,positions,*,validate=True):
        b,h,dk,dv=self.dims
        check_qkv(k,k,v,validate=validate)
        if k.shape[:2]!=(b,h) or k.shape[-1]!=dk or v.shape[-1]!=dv or k.device!=self.device or k.dtype!=self.dtype:
            raise ValueError("Invalid KV cache block")
        count=k.shape[2]
        end=self.length+count
        if self.capacity is not None and end>self.capacity:
            raise ValueError("KV cache capacity exceeded")
        p=position_ids(positions,count,k.device) if validate else positions
        if validate and ((p[1:]<=p[:-1]).any() or (self.length and p[0]<=self._positions[self.length-1])):
            raise ValueError("Cache position IDs must be strictly increasing")
        if self.capacity is not None:
            self._keys[:,:,self.length:end].copy_(k)
            self._values[:,:,self.length:end].copy_(v)
            self._positions[self.length:end].copy_(p)
        elif self.length:
            self._keys=torch.cat((self._keys,k),dim=2)
            self._values=torch.cat((self._values,v),dim=2)
            self._positions=torch.cat((self._positions,p))
        else:
            self._keys,self._values,self._positions=k.clone(),v.clone(),p.clone()
        self.length=end

    @torch.inference_mode()
    def attend(self,q,positions,*,validate=True):
        k,v,p=self.view()
        qpos=position_ids(positions,q.shape[2],q.device) if validate else positions
        return dense_attention(q,k,v,align_mask(qpos,p),validate=validate)


class DecodeModule(torch.nn.Module):
    """Same bias-free parameters on both full and cached paths."""
    def __init__(self,dim,heads,dk,dv,*,device,dtype):
        super().__init__()
        self.heads=heads
        self.dk=dk
        self.dv=dv
        self.query=torch.nn.Linear(dim,heads*dk,bias=False,device=device,dtype=dtype)
        self.key=torch.nn.Linear(dim,heads*dk,bias=False,device=device,dtype=dtype)
        self.value=torch.nn.Linear(dim,heads*dv,bias=False,device=device,dtype=dtype)
        self.output=torch.nn.Linear(heads*dv,dim,bias=False,device=device,dtype=dtype)

    def project(self,x):
        b,n,_=x.shape
        return tuple(layer(x).reshape(b,n,self.heads,d).transpose(1,2)
                     for layer,d in ((self.query,self.dk),(self.key,self.dk),(self.value,self.dv)))

    def project_output(self,z):
        return self.output(z.transpose(1,2).flatten(2))

    def forward(self,x,positions):
        q,k,v=self.project(x)
        return self.project_output(dense_attention(q,k,v,align_mask(positions,positions),validate=False))

    @torch.inference_mode()
    def decode(self,x,positions,cache,*,validate=False):
        q,k,v=self.project(x)
        cache.append(k,v,positions,validate=validate)
        return self.project_output(cache.attend(q,positions,validate=validate))

    def make_cache(self,batch,capacity=None):
        param=self.query.weight
        return KVCache(batch,self.heads,self.dk,self.dv,dtype=param.dtype,device=param.device,capacity=capacity)

