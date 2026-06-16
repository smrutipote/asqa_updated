import unittest
import numpy as np
from keras.layers import RNN
from keras import backend as K
from keras.engine.base_layer import Layer

class DummyCell:
    def __init__(self, state_size):
        self.state_size = state_size

class TestRNNStateSize(unittest.TestCase):
    def test_state_size_list(self):
        # Cell with multiple state sizes
        cell = DummyCell(state_size=[5, 3])
        rnn_layer = RNN(cell, return_state=True, return_sequences=False)

        # Build the layer by calling it on an input
        inputs = K.placeholder(shape=(2, 4, 7))
        outputs = rnn_layer(inputs)

        # outputs should be a list: [output, state1, state2]
        self.assertIsInstance(outputs, list)
        self.assertEqual(len(outputs), 3)

        # Check output shape
        output = outputs[0]
        self.assertEqual(output.shape.as_list(), [2, 5])

        # Check states shapes
        state1 = outputs[1]
        state2 = outputs[2]
        self.assertEqual(state1.shape.as_list(), [2, 5])
        self.assertEqual(state2.shape.as_list(), [2, 3])

    def test_state_size_scalar(self):
        # Cell with scalar state size
        cell = DummyCell(state_size=6)
        rnn_layer = RNN(cell, return_state=True, return_sequences=False)

        inputs = K.placeholder(shape=(3, 10, 8))
        outputs = rnn_layer(inputs)

        self.assertIsInstance(outputs, list)
        self.assertEqual(len(outputs), 2)

        output = outputs[0]
        self.assertEqual(output.shape.as_list(), [3, 6])

        state = outputs[1]
        self.assertEqual(state.shape.as_list(), [3, 6])

if __name__ == '__main__':
    unittest.main()
