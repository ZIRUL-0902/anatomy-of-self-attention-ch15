import unittest
import torch
from src.linear_attention import elu_plus_one,linear_attention


class LinearTests(unittest.TestCase):
    def test_canonical(self):
        q,k,v=[torch.tensor(x,dtype=torch.float64)[None,None]
               for x in ([[1,2]],[[1,0],[1,1]],[[2],[4]])]
        z,t,c=linear_attention(q,k,v,precomputed_features=True,details=True)
        self.assertEqual(z.item(),3.5)
        self.assertEqual(t.flatten().tolist(),[6,4])
        self.assertEqual(c.flatten().tolist(),[2,1])

    def test_matched_kernels(self):
        q=torch.randn(2,3,8,5,generator=torch.Generator().manual_seed(42),dtype=torch.float64)
        k=q.roll(2,2)
        v=k[...,:2]
        for causal in (False,True):
            actual,t,c=linear_attention(q,k,v,causal=causal,details=True)
            expected=linear_attention(q,k,v,implementation="dense",causal=causal)
            torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-12)
            self.assertEqual(t.shape,(2,3,5,2))
            self.assertEqual(c.shape,(2,3,5))
        k2=k.clone()
        k2[:,:,5:]+=100
        torch.testing.assert_close(linear_attention(q,k2,v,causal=True)[:,:,:5],actual[:,:,:5])

    def test_epsilon_and_finiteness(self):
        q,k,v=torch.zeros(1,1,2,3),torch.zeros(1,1,2,3),torch.ones(1,1,2,4)
        for mode in ("factorized","dense"):
            self.assertTrue((linear_attention(q,k,v,implementation=mode,precomputed_features=True)==0).all())
        self.assertTrue(elu_plus_one(torch.tensor([-1e10,1e10])).isfinite().all())

