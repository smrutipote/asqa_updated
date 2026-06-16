import unittest
import numpy as np
from keras.models import Sequential
from keras.layers import Dense, InputLayer

class TestSequentialBatchShapeDtype(unittest.TestCase):
    def test_batch_shape_and_dtype_preserved(self):
        # Create a simple Sequential model with InputLayer specifying batch_input_shape and dtype
        model = Sequential()
        model.add(InputLayer(batch_input_shape=(None, 10), dtype='float32'))
        model.add(Dense(5))

        # The batch_input_shape and dtype should be accessible from the first layer
        first_layer = model.layers[0]
        self.assertEqual(first_layer.batch_input_shape, (None, 10))
        self.assertEqual(first_layer.dtype, 'float32')

        # Now create a nested Sequential model
        nested = Sequential()
        nested.add(InputLayer(batch_input_shape=(None, 10), dtype='float64'))
        nested.add(Dense(5))

        outer = Sequential()
        outer.add(nested)
        outer.add(Dense(3))

        # The batch_input_shape and dtype should be accessible from the nested first layer
        first_layer_outer = outer.layers[0]
        # Traverse down to the innermost first layer
        inner_first_layer = first_layer_outer.layers[0]
        while hasattr(inner_first_layer, 'layers') and len(inner_first_layer.layers) > 0:
            inner_first_layer = inner_first_layer.layers[0]

        self.assertEqual(inner_first_layer.batch_input_shape, (None, 10))
        self.assertEqual(inner_first_layer.dtype, 'float64')

if __name__ == '__main__':
    unittest.main()
