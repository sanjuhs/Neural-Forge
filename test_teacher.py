import unittest
import torch
from night_teacher import distill


class DistillTests(unittest.TestCase):
    def test_gradients(self):
        torch.manual_seed(5)
        x = torch.randn(1,4,5,requires_grad=True)
        y = torch.randn_like(x,requires_grad=True)
        labels = torch.tensor([[1,4,2,-100]])
        t = 1.7
        obj = distill(x,y,labels,.25,t)
        obj.backward()
        self.assertIsNone(y.grad)
        torch.testing.assert_close(x.grad[0,-1],torch.zeros(5))
        target = torch.nn.functional.one_hot(labels[0,:3],5)
        exact = (.75*(x.softmax(-1)[0,:3]-target)+.25*t*((x/t).softmax(-1)-(y/t).softmax(-1))[0,:3])/3
        torch.testing.assert_close(x.grad[0,:3],exact)
