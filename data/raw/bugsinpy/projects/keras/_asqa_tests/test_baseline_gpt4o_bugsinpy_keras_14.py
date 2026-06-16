import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.metrics import sparse_top_k_categorical_accuracy

def test_sparse_top_k_categorical_accuracy():
    # Case 1: y_true shape (num_samples, 1)
    y_true_2d = np.array([[2], [0], [1]])
    y_pred = np.array([[0.1, 0.2, 0.7],
                       [0.8, 0.1, 0.1],
                       [0.05, 0.9, 0.05]])
    y_true_2d_tf = tf.constant(y_true_2d, dtype=tf.float32)
    y_pred_tf = tf.constant(y_pred, dtype=tf.float32)

    result_2d = sparse_top_k_categorical_accuracy(y_true_2d_tf, y_pred_tf, k=1)
    # Expected: all correct predictions, so mean should be 1.0
    assert np.isclose(result_2d.numpy(), 1.0), f"Expected 1.0 but got {result_2d.numpy()}"

    # Case 2: y_true shape (num_samples,) (already flattened)
    y_true_1d = np.array([2, 0, 1])
    y_true_1d_tf = tf.constant(y_true_1d, dtype=tf.float32)
    result_1d = sparse_top_k_categorical_accuracy(y_true_1d_tf, y_pred_tf, k=1)
    assert np.isclose(result_1d.numpy(), 1.0), f"Expected 1.0 but got {result_1d.numpy()}"

    # Case 3: y_true shape (num_samples, 1) with k=2
    result_k2 = sparse_top_k_categorical_accuracy(y_true_2d_tf, y_pred_tf, k=2)
    # All true labels are in top 2 predictions, so mean should be 1.0
    assert np.isclose(result_k2.numpy(), 1.0), f"Expected 1.0 but got {result_k2.numpy()}"

    print("All tests passed for sparse_top_k_categorical_accuracy.")

if __name__ == '__main__':
    test_sparse_top_k_categorical_accuracy()
