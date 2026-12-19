"""Test algebra and causal ordering with small scalar stand-ins, without CUDA."""
from types import SimpleNamespace as N
import unittest
from submission import PiecewiseDecode


class Scalar:
    def __init__(self,x):
        self.x=x
    def copy_(self,v):
        self.x=v.x
    def __add__(self,v):
        return Scalar(self.x+v.x)
    def view(self,*_):
        return self
    def transpose(self,*_):
        return self


class SegmentTests(unittest.TestCase):
    def test_segment_boundaries(self):
        decoder=PiecewiseDecode.__new__(PiecewiseDecode)
        decoder.token=Scalar(5)
        decoder.pos=Scalar(7)
        decoder.residual,decoder.attn=Scalar(0),Scalar(0)
        decoder.cos,decoder.sin=Scalar(0),Scalar(0)
        decoder.rope=lambda q,k,c,s:(q+c,k+s)
        def times(n):
            return lambda x:Scalar(x.x*n)
        decoder.model=N(embed_tokens=times(2),rotary_emb=lambda x,p:(p,p+Scalar(1)),norm=times(3))
        decoder.target=N(lm_head=times(2))
        decoder.layers=[N(input_layernorm=times(3),post_attention_layernorm=times(2),
                          mlp=times(4),self_attn=N(head_dim=1,q_proj=times(1),
                          k_proj=times(2),v_proj=times(3),o_proj=times(5))) for _ in range(2)]
        for i,expected in enumerate([10,135]):
            q,k,v=decoder._segment(i)
            self.assertEqual(decoder.residual.x,expected)
            self.assertEqual((q.x,k.x,v.x),(expected*3+7,expected*6+8,expected*9))
            decoder.attn.copy_(Scalar(i+1))
        self.assertEqual(decoder._segment(2).x,(135+2*5)*9*6)
