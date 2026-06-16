import unittest
import numpy as np
import tensorflow as tf
from keras import backend as K

class TestCTCBatchCost(unittest.TestCase):
    def test_ctc_batch_cost_squeeze_axis(self):
        # Prepare dummy data
        batch_size = 2
        time_steps = 5
        num_classes = 3

        # y_true shape: (batch_size, max_label_length)
        y_true = np.array([[1, 2, 0], [1, 0, 0]], dtype=np.int32)

        # y_pred shape: (batch_size, time_steps, num_classes)
        y_pred = np.random.rand(batch_size, time_steps, num_classes).astype(np.float32)
        y_pred = y_pred / np.sum(y_pred, axis=2, keepdims=True)  # normalize to probabilities

        # input_length shape: (batch_size, 1) to test squeeze with axis
        input_length = np.array([[time_steps], [time_steps]], dtype=np.int32)

        # label_length shape: (batch_size, 1) to test squeeze with axis
        label_length = np.array([[2], [1]], dtype=np.int32)

        # Use K.ctc_batch_cost
        # This will call the patched function
        cost = K.ctc_batch_cost(y_true, y_pred, input_length, label_length)

        # cost shape should be (batch_size, 1)
        self.assertEqual(cost.shape, (batch_size, 1))

        # cost values should be finite
        self.assertTrue(np.all(np.isfinite(cost)))

if __name__ == '__main__':
    unittest.main()
