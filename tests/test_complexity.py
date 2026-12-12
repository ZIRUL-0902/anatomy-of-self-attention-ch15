import unittest
from src.complexity import *
from scripts.verify_ch15_numerical_examples import verify_examples


class ComplexityTests(unittest.TestCase):
    def test_pairs(self):
        self.assertEqual(dense_pair_count(5,7),35)
        for n in (1,8,11):
            self.assertEqual(causal_pair_count(n),sum(i+1 for i in range(n)))
            for w in (1,3,n,n+5):
                self.assertEqual(sliding_window_pair_count(n,w),sum(min(i+1,w) for i in range(n)))

    def test_unequal_width(self):
        self.assertEqual(attention_core_flops(2,3,5,7,11,13),10080)
        self.assertEqual(attention_parameter_count(12,4,2,3,5),576)
        self.assertEqual(projection_flops(2,7,12,4,2,3,5),16128)

    def test_storage(self):
        self.assertEqual(attention_matrix_bytes(2,4,5,7,8),2240)
        self.assertEqual(kv_cache_bytes(3,2,7,4,5,6,2),3696)
        self.assertEqual(bytes_to_mib(2**20),1.)
        self.assertEqual(bytes_to_gib(2**30),1.)

    def test_bad_dimensions(self):
        for value in (True,0,-1,1.3):
            with self.assertRaises(ValueError):
                dense_pair_count(5,value)
        with self.assertRaises(ValueError):
            complexity_state(h_q=7,h_kv=2)

    def test_all_canonical_exercises(self):
        self.assertEqual(verify_examples()["complexity"]["exercises"],(1,1.5,122944,524800,10485760))

