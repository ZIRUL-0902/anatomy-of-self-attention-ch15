import math
import unittest
import torch
from src.dense_attention import *


class DenseTests(unittest.TestCase):
    def test_canonical(self):
        q,k,v=canonical_qkv()
        r=dense_attention(q,k,v,details=True)
        torch.testing.assert_close(r["S"][0,0],torch.tensor([[.32,.04,.02],[.68,.36,.18],[1.06,.72,.36]],dtype=q.dtype))
        torch.testing.assert_close(r["L"],r["S"]/math.sqrt(2))
        torch.testing.assert_close(r["A"].sum(-1),torch.ones_like(r["A"][...,0]))
        torch.testing.assert_close(r["Z"],official_sdpa(q,k,v))

    def test_rectangular(self):
        q=torch.ones(2,3,5,7,dtype=torch.float64)
        k=torch.zeros(2,3,2,7,dtype=q.dtype)
        v=torch.arange(2*3*2*4,dtype=q.dtype).reshape(2,3,2,4)
        mask=torch.tensor([[True,False],[False,True],[True,True],[True,False],[False,True]])
        z=dense_attention(q,k,v,mask)
        torch.testing.assert_close(z[:,:,1],v[:,:,1])
        torch.testing.assert_close(z[:,:,2],v.mean(-2))
        torch.testing.assert_close(z,official_sdpa(q,k,v,mask))

    def test_empty_policy(self):
        q,k,v=canonical_qkv()
        mask=torch.zeros(3,3,dtype=torch.bool)
        with self.assertRaises(ValueError):
            dense_attention(q,k,v,mask)
        self.assertTrue((dense_attention(q,k,v,mask,empty_policy="zero")==0).all())

    def test_reject_invalid(self):
        q,k,v=canonical_qkv()
        for bad in (q*torch.inf,q.to(torch.complex128),q[0]):
            with self.assertRaises(ValueError):
                dense_attention(bad,k,v)

