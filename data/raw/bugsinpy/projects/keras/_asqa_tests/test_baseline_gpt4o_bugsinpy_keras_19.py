import unittest
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import RNN, LSTMCell, StackedRNNCells

class TestStackedRNNCellsOutputSize(unittest.TestCase):
    def test_output_size_property(self):
        # Create two LSTM cells
        cell1 = LSTMCell(4)
        cell2 = LSTMCell(3)
        # Stack them
        stacked_cells = StackedRNNCells([cell1, cell2])
        # The output_size should be the output_size of the last cell
        self.assertEqual(stacked_cells.output_size, 3)

    def test_rnn_with_stacked_cells_output_shape(self):
        # Create two LSTM cells
        cell1 = LSTMCell(4)
        cell2 = LSTMCell(3)
        stacked_cells = StackedRNNCells([cell1, cell2])
        rnn_layer = RNN(stacked_cells, return_sequences=True, return_state=True)

        # Input shape: batch_size=2, timesteps=5, features=6
        inputs = tf.random.uniform((2, 5, 6))
        outputs = rnn_layer(inputs)

        # outputs[0] is the sequence output
        # outputs[1:] are the states
        output_seq = outputs[0]
        states = outputs[1:]

        # The output shape should be (2, 5, 3) because last cell units=3
        self.assertEqual(output_seq.shape, (2, 5, 3))

        # The states length should be sum of states of both cells
        # Each LSTMCell has 2 states (h, c)
        self.assertEqual(len(states), 4)

    def test_reverse_state_order_warning(self):
        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _ = StackedRNNCells([LSTMCell(2), LSTMCell(2)], reverse_state_order=True)
            self.assertTrue(any('deprecated' in str(warn.message) for warn in w))

if __name__ == '__main__':
    unittest.main()
