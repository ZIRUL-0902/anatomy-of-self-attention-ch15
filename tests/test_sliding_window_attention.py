import unittest
import torch
from src.dense_attention import align_mask,dense_attention
from src.sliding_window_attention import sliding_window_attention


class WindowTests(unittest.TestCase):
    def test_edges_window_orientation(self):
        q=torch.randn(2,3,8,5,generator=torch.Generator().manual_seed(42),dtype=torch.float64)
        k=q.roll(1,2)
        v=k[...,:2]
        p=torch.arange(8)
        self.assertEqual(align_mask(p,p,3).sum(),21)
        self.assertEqual(align_mask(p,p,3)[5].nonzero().flatten().tolist(),[3,4,5])
        for w in (1,3,8,11):
            torch.testing.assert_close(sliding_window_attention(q,k,v,w),dense_attention(q,k,v,align_mask(p,p,w)))
        torch.testing.assert_close(sliding_window_attention(q,k,v,1),v)

    def test_future_invariance(self):
        q=torch.randn(1,2,8,5,generator=torch.Generator().manual_seed(42))
        v=q[...,:3]
        k_f,v_f=q.clone(),v.clone()
        k_f[:,:,6:]+=100
        v_f[:,:,6:]-=100
        a=sliding_window_attention(q,q,v,3)
        b=sliding_window_attention(q,k_f,v_f,3)
        torch.testing.assert_close(a[:,:,:6],b[:,:,:6])

