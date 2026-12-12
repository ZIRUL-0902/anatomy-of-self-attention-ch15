import unittest
import torch
from src.dense_attention import align_mask,dense_attention
from src.tiled_attention import tiled_attention


class TilingTests(unittest.TestCase):
    def setUp(self):
        g=torch.Generator().manual_seed(42)
        self.q,self.k,self.v=[torch.randn(s,generator=g,dtype=torch.float64)
                              for s in ((2,3,5,4),(2,3,7,4),(2,3,7,6))]

    def test_different_tiles_no_full_scores(self):
        ref=dense_attention(self.q,self.k,self.v)
        for qb,kb in ((1,1),(3,4),(5,7),(11,11)):
            stats={}
            z=tiled_attention(self.q,self.k,self.v,qb,kb,stats=stats)
            torch.testing.assert_close(z,ref,atol=1e-12,rtol=1e-12)
            self.assertNotEqual(stats["max_score_tile"],[5,7])

    def test_absolute_rectangular_and_padding(self):
        qp,kp=torch.arange(8,13),torch.arange(6,13)
        valid=torch.tensor([[False,True,True,True,False,True,True],[True]*7])
        ref=dense_attention(self.q,self.k,self.v,align_mask(qp,kp,3)&valid[:,None,None,:])
        z=tiled_attention(self.q,self.k,self.v,2,3,query_positions=qp,key_positions=kp,key_valid=valid,
                          window=3,key_order=[2,0,1])
        torch.testing.assert_close(z,ref,atol=1e-12,rtol=1e-12)

