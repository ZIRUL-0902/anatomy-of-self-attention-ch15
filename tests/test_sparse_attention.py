import unittest
import torch
from src.dense_attention import dense_attention
from src.sparse_attention import *


class SparseTests(unittest.TestCase):
    def test_patterns(self):
        predicates={
            "dense":lambda i,j:True,"causal":lambda i,j:j<=i,"local causal":lambda i,j:0<=i-j<3,
            "strided":lambda i,j:j<=i and (i-j)%3==0,
            "block-sparse":lambda i,j:j<=i and i//4==j//4,
            "local-plus-global":lambda i,j:0<=i-j and (i-j<3 or j in (0,4,8))}
        for pattern in PATTERNS:
            mask=connectivity(12,pattern)
            self.assertEqual(mask.tolist(),[[predicates[pattern](i,j) for j in range(12)] for i in range(12)])

    def test_indexed_reference_and_padding(self):
        q=torch.randn(1,2,12,5,generator=torch.Generator().manual_seed(42),dtype=torch.float64)
        k=q.roll(2,2)
        v=k[...,:3]
        for pattern in PATTERNS:
            mask=connectivity(12,pattern)
            stats={}
            z=indexed_sparse_attention(q,k,v,legal_sources(mask),chunk_size=5,stats=stats)
            torch.testing.assert_close(z,dense_attention(q,k,v,mask))
            self.assertEqual(stats["legal_pairs_per_head"],mask.sum())
            self.assertEqual(stats["evaluated_slots_per_head"],mask.sum()+stats["padded_slots_per_head"])

