import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.metrics import sparse_categorical_accuracy

def test_sparse_categorical_accuracy_with_flat_and_nonflat_labels():
    # Create dummy predictions (logits or probabilities)
    y_pred = np.array([[0.1, 0.9, 0.0],
                       [0.8, 0.1, 0.1],
                       [0.2, 0.2, 0.6]], dtype=np.float32)

    # Case 1: y_true as shape (num_samples,) with integer labels
    y_true_flat = np.array([1, 0, 2], dtype=np.int32)

    # Case 2: y_true as shape (num_samples, 1) with integer labels
    y_true_nonflat = np.array([[1], [0], [2]], dtype=np.int32)

    # Convert to tensors
    y_pred_tf = tf.convert_to_tensor(y_pred)
    y_true_flat_tf = tf.convert_to_tensor(y_true_flat)
    y_true_nonflat_tf = tf.convert_to_tensor(y_true_nonflat)

    # Compute accuracy for flat labels
    acc_flat = sparse_categorical_accuracy(y_true_flat_tf, y_pred_tf)
    # Compute accuracy for non-flat labels
    acc_nonflat = sparse_categorical_accuracy(y_true_nonflat_tf, y_pred_tf)

    # Both should be equal and all ones (all predictions match labels)
    acc_flat_np = K.eval(acc_flat)
    acc_nonflat_np = K.eval(acc_nonflat)

    assert np.allclose(acc_flat_np, np.array([1., 1., 1.])), f"Flat labels accuracy failed: {acc_flat_np}"
    assert np.allclose(acc_nonflat_np, np.array([1., 1., 1.])), f"Non-flat labels accuracy failed: {acc_nonflat_np}"

    print("Test passed: sparse_categorical_accuracy handles both flat and non-flat y_true correctly.")

if __name__ == '__main__':
    test_sparse_categorical_accuracy_with_flat_and_nonflat_labels()
