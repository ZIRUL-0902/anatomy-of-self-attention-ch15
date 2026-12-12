import unittest
import torch
from src.dense_attention import align_mask,dense_attention
from src.kv_cache import KVCache
from scripts.verify_ch15_numerical_examples import verify_examples


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.k=torch.arange(30,dtype=torch.float64).reshape(1,2,5,3)
        self.v=self.k[...,:2]
        self.p=torch.arange(5,15,2)

    def test_appends_and_reset(self):
        for count in (None,5):
            c=KVCache(1,2,3,2,dtype=self.k.dtype,device="cpu",capacity=count)
            c.append(self.k[:,:,:2],self.v[:,:,:2],self.p[:2])
            self.assertEqual(c.length,2)
            c.append(self.k[:,:,2:],self.v[:,:,2:],self.p[2:])
            self.assertEqual(c.length,5)
            torch.testing.assert_close(c.view()[0],self.k)
            torch.testing.assert_close(c.view()[1],self.v)
            c.reset()
            with self.assertRaises(ValueError):
                c.view()
            c.append(self.k[:,:,:1],self.v[:,:,:1],self.p[:1])
            self.assertEqual(c.view()[0].shape[2],1)

    def test_overflow_keeps_previous_state(self):
        c=KVCache(1,2,3,2,dtype=self.k.dtype,device="cpu",capacity=4)
        c.append(self.k[:,:,:3],self.v[:,:,:3],self.p[:3])
        with self.assertRaises(ValueError):
            c.append(self.k[:,:,3:],self.v[:,:,3:],self.p[3:])
        self.assertEqual(c.length,3)
        torch.testing.assert_close(c.view()[0],self.k[:,:,:3])

    def test_absolute_positions(self):
        c=KVCache(1,2,3,2,dtype=self.k.dtype,device="cpu",capacity=8)
        c.append(self.k,self.v,self.p)
        q=self.k[:,:,2:4]/20
        desired=dense_attention(q,self.k,self.v,align_mask(self.p[2:4],self.p))
        torch.testing.assert_close(c.attend(q,self.p[2:4]),desired)

    def test_full_prefix_and_two_layers(self):
        checks=verify_examples()["checks"]
        for key in ("cache incremental None","cache incremental 9","two-layer per-layer caching",
                    "cache multiple new queries 9"):
            self.assertEqual(checks[key]["status"],"PASS")

