import unittest
import numpy as np
from keras.engine.input_layer import InputLayer

class TestInputLayerMaskingSupport(unittest.TestCase):
    def test_supports_masking_flag(self):
        # Create InputLayer with sparse=False
        layer = InputLayer(input_shape=(10,), sparse=False)
        self.assertTrue(layer.supports_masking, "InputLayer should support masking")

    def test_supports_masking_with_sparse_true(self):
        # Create InputLayer with sparse=True
        layer = InputLayer(input_shape=(10,), sparse=True)
        self.assertTrue(layer.supports_masking, "InputLayer should support masking even if sparse=True")

    def test_supports_masking_default(self):
        # Create InputLayer without specifying sparse
        layer = InputLayer(input_shape=(10,))
        self.assertTrue(layer.supports_masking, "InputLayer should support masking by default")

if __name__ == '__main__':
    unittest.main()
