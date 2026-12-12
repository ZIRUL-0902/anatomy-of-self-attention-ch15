import unittest
import torch
from src.grouped_query_attention import grouped_query_attention,kv_tensor_bytes
from src.complexity import attention_parameter_count


class GroupedTests(unittest.TestCase):
    def setUp(self):
        g=torch.Generator().manual_seed(42)
        self.q,self.k,self.v=(torch.randn(s,generator=g,dtype=torch.float64)
                              for s in ((3,8,5,4),(3,2,7,4),(3,2,7,3)))

    def test_group_and_broadcast(self):
        mask=torch.ones(3,1,1,7,dtype=torch.bool)
        mask[:,:,0,0]=False
        for h in (1,2,8):
            k=self.k[:,:1].expand(-1,h,-1,-1) if h!=2 else self.k
            v=self.v[:,:1].expand(-1,h,-1,-1) if h!=2 else self.v
            ref=grouped_query_attention(self.q,k,v,mask,implementation="repeat")
            torch.testing.assert_close(grouped_query_attention(self.q,k,v,mask),ref,atol=1e-12,rtol=1e-12)
            self.assertEqual(kv_tensor_bytes(k,v),3*h*7*7*8)

    def test_bad_group(self):
        with self.assertRaises(ValueError):
            grouped_query_attention(self.q[:,:7],self.k,self.v)

    def test_official_same_definition(self):
        ref=grouped_query_attention(self.q,self.k,self.v,implementation="repeat")
        try:
            z=grouped_query_attention(self.q,self.k,self.v,implementation="official")
        except (TypeError,NotImplementedError,RuntimeError) as exc:
            self.skipTest(f"Official GQA unavailable: {exc}")
        torch.testing.assert_close(z,ref,atol=1e-12,rtol=1e-12)

    def test_projection_parameters(self):
        d,h,k,v=16,8,3,2
        for hk in (8,2,1):
            weights=[torch.empty(d,h*k),torch.empty(d,hk*k),torch.empty(d,hk*v),torch.empty(h*v,d)]
            self.assertEqual(sum(t.numel() for t in weights),attention_parameter_count(d,h,hk,k,v))

