import numpy as np
import tensorflow as tf
from keras import backend as K
from keras.metrics import sparse_top_k_categorical_accuracy

def test_sparse_top_k_categorical_accuracy():
    """Test sparse_top_k_categorical_accuracy with different input shapes."""
    
    # Test case 1: y_true with shape (batch_size,) - should work correctly
    y_true_1d = tf.constant([0, 1, 2], dtype=tf.int32)
    y_pred = tf.constant([[0.1, 0.9, 0.0], [0.2, 0.8, 0.0], [0.3, 0.4, 0.3]], dtype=tf.float32)
    
    result_1d = sparse_top_k_categorical_accuracy(y_true_1d, y_pred, k=2)
    print(f"1D result: {result_1d}")
    
    # Test case 2: y_true with shape (batch_size, 1) - the problematic case
    y_true_2d = tf.constant([[0], [1], [2]], dtype=tf.int32)
    
    result_2d = sparse_top_k_categorical_accuracy(y_true_2d, y_pred, k=2)
    print(f"2D result: {result_2d}")
    
    # Test case 3: y_true with one-hot encoding (batch_size, num_classes)
    y_true_onehot = tf.constant([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=tf.int32)
    
    # This should demonstrate the bug - K.max will return class indices
    # but K.flatten will flatten the entire one-hot vector
    try:
        result_onehot_old = K.mean(K.in_top_k(y_pred, K.cast(K.max(y_true_onehot, axis=-1), 'int32'), 2), axis=-1)
        print(f"One-hot with K.max: {result_onehot_old}")
    except Exception as e:
        print(f"Error with K.max approach: {e}")
    
    try:
        result_onehot_new = sparse_top_k_categorical_accuracy(y_true_onehot, y_pred, k=2)
        print(f"One-hot with K.flatten: {result_onehot_new}")
    except Exception as e:
        print(f"Error with K.flatten approach: {e}")
    
    # Test case 4: Edge case with multi-dimensional y_true
    y_true_3d = tf.constant([[[0]], [[1]], [[2]]], dtype=tf.int32)
    
    try:
        result_3d = sparse_top_k_categorical_accuracy(y_true_3d, y_pred, k=2)
        print(f"3D result: {result_3d}")
    except Exception as e:
        print(f"Error with 3D input: {e}")
    
    # Verify the results are as expected
    with tf.Session() as sess:
        r1d = sess.run(result_1d)
        r2d = sess.run(result_2d)
        
        print(f"\nFinal results:")
        print(f"1D shape result: {r1d}")
        print(f"2D shape result: {r2d}")
        
        # These should be equal for correct behavior
        assert np.allclose(r1d, r2d), f"Results should be equal but got {r1d} vs {r2d}"

if __name__ == "__main__":
    test_sparse_top_k_categorical_accuracy()