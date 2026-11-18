"""Test MMS-to-MAS axis conversion and path validation without a GPU."""
import sys
import types
import unittest
from unittest.mock import patch
import numpy as np
from src.generation.mms_pilot import MAS_ADAPTER_SOURCE


class TensorFixture:
    def __init__(self,value):self.value=np.asarray(value)
    @property
    def ndim(self):return self.value.ndim
    @property
    def shape(self):return self.value.shape
    @property
    def dtype(self):return self.value.dtype
    def transpose(self,a,b):return TensorFixture(self.value.swapaxes(a,b))
    def contiguous(self):return TensorFixture(np.ascontiguousarray(self.value))
    def any(self,dim):return TensorFixture(self.value.any(axis=dim))
    def sum(self,dim):return TensorFixture(self.value.sum(axis=dim))
    def to(self,dtype):return TensorFixture(self.value.astype(dtype))
    def __mul__(self,other):return TensorFixture(self.value*other.value)
    def __rsub__(self,other):return TensorFixture(other-self.value)


class AlignmentAdapterTests(unittest.TestCase):
    def run_adapter(self,backend):
        module=types.ModuleType('monotonic_alignment_search')
        module.maximum_path=backend
        fake_torch=types.SimpleNamespace(
            equal=lambda a,b:np.array_equal(a.value,b.value),
            any=lambda x:bool(np.any(x.value)))
        namespace={'torch':fake_torch}
        with patch.dict(sys.modules,{'monotonic_alignment_search':module}):
            exec(MAS_ADAPTER_SOURCE,namespace)
        value=TensorFixture(np.ones((1,7,3),dtype=np.float32))
        return namespace['maximum_path'](value,value)

    def test_transposes_both_inputs_and_returns_mms_orientation(self):
        def backend(value,mask):
            self.assertEqual(value.shape,(1,3,7))
            self.assertEqual(mask.shape,(1,3,7))
            path=np.zeros((1,3,7),dtype=np.float32)
            for frame,text in enumerate([0,0,1,1,1,2,2]):path[0,text,frame]=1
            return TensorFixture(path)
        result=self.run_adapter(backend)
        self.assertEqual(result.shape,(1,7,3))
        np.testing.assert_array_equal(result.value.sum(-1),np.ones((1,7)))

    def test_invalid_empty_alignment_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'each valid audio frame'):
            self.run_adapter(lambda value,mask:TensorFixture(np.zeros(value.shape,dtype=np.float32)))
