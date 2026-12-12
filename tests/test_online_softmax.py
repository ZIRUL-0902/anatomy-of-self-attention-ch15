import math
import unittest
import torch
from scripts.verify_ch15_numerical_examples import online_state
from src.dense_attention import masked_softmax
from src.online_softmax import online_softmax


class OnlineTests(unittest.TestCase):
    def test_trace(self):
        state=online_state()
        self.assertAlmostEqual(state["output"],3)
        a,b=state["trace"]
        for actual,expected in zip((a["m"],a["normalizer"],a["u"],b["m"],b["alpha"],b["normalizer"],b["u"]),
                                   (math.log(2),1.5,2.5,math.log(4),.5,2.5,7.5)):
            self.assertAlmostEqual(actual,expected)

    def test_partial_reordered_and_large(self):
        l=torch.tensor([[1000.,-1000.,999.,998.,997.],[-500.,-502.,-503.,-499.,-501.]],dtype=torch.float64)
        v=torch.arange(15,dtype=l.dtype).reshape(5,3)
        mask=torch.tensor([[False,False,True,True,True],[True,True,False,True,True]])
        for step in (1,2,4,5,10):
            order=range(math.ceil(5/step)-1,-1,-1)
            torch.testing.assert_close(online_softmax(l,v,step,mask,order=order),masked_softmax(l,mask)@v)

    def test_empty_and_invalid(self):
        l,v=torch.ones(2,3),torch.ones(3,4)
        with self.assertRaises(ValueError):
            online_softmax(l,v,2,torch.zeros_like(l,dtype=torch.bool))
        self.assertTrue((online_softmax(l,v,2,torch.zeros_like(l,dtype=torch.bool),empty_policy="zero")==0).all())
        for order in ([0,0],[0.,1.]):
            with self.assertRaises(ValueError):
                online_softmax(l,v,2,order=order)
        with self.assertRaises(ValueError):
            online_softmax(l.to(torch.complex64),v,2)

