import unittest
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, LSTM, Bidirectional
from tensorflow.keras.models import Model

class BidirectionalInitialStateTest(unittest.TestCase):
    def test_bidirectional_initial_state_list(self):
        # Create a simple Bidirectional LSTM
        inputs = Input(shape=(5, 10))
        lstm = LSTM(4, return_state=True)
        bi_lstm = Bidirectional(lstm)

        # Create initial states for forward and backward LSTM
        # LSTM has 2 states: hidden state and cell state
        # So total 4 states for Bidirectional
        h0 = tf.zeros((1, 4))
        c0 = tf.zeros((1, 4))
        h1 = tf.zeros((1, 4))
        c1 = tf.zeros((1, 4))

        # Pass initial states as a list
        outputs = bi_lstm(inputs, initial_state=[h0, c0, h1, c1])

        # Build model
        model = Model(inputs=inputs, outputs=outputs)

        # Run prediction
        x = np.random.random((1, 5, 10)).astype(np.float32)
        y = model.predict(x)

        # Check output shape
        self.assertEqual(y[0].shape, (1, 4 * 2))  # output shape

    def test_bidirectional_initial_state_mixed_tensor_error(self):
        inputs = Input(shape=(5, 10))
        lstm = LSTM(4, return_state=True)
        bi_lstm = Bidirectional(lstm)

        # Create one Keras tensor and one numpy array to mix
        h0 = tf.zeros((1, 4))
        c0 = np.zeros((1, 4))  # numpy array, not Keras tensor
        h1 = tf.zeros((1, 4))
        c1 = tf.zeros((1, 4))

        with self.assertRaises(ValueError) as context:
            _ = bi_lstm(inputs, initial_state=[h0, c0, h1, c1])

        self.assertIn('cannot be specified with a mix of Keras tensors and non-Keras tensors', str(context.exception))

    def test_bidirectional_initial_state_odd_length_error(self):
        inputs = Input(shape=(5, 10))
        lstm = LSTM(4, return_state=True)
        bi_lstm = Bidirectional(lstm)

        h0 = tf.zeros((1, 4))
        c0 = tf.zeros((1, 4))
        h1 = tf.zeros((1, 4))

        with self.assertRaises(ValueError) as context:
            _ = bi_lstm(inputs, initial_state=[h0, c0, h1])

        self.assertIn('the state should be a list containing the states of the underlying RNNs', str(context.exception))

if __name__ == '__main__':
    unittest.main()
