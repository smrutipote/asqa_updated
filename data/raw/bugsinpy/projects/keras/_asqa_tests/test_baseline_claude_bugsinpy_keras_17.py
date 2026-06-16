import numpy as np
import tensorflow as tf
from keras import backend as K
from keras.metrics import sparse_categorical_accuracy

def test_sparse_categorical_accuracy():
    """Test sparse_categorical_accuracy with different input shapes"""
    
    # Test case 1: Standard case - y_true shape (batch_size,), y_pred shape (batch_size, num_classes)
    y_true_1d = K.constant([0, 1, 2], dtype='int32')
    y_pred_2d = K.constant([[0.9, 0.1, 0.0],
                           [0.1, 0.8, 0.1], 
                           [0.2, 0.2, 0.6]], dtype='float32')
    
    result_1d = sparse_categorical_accuracy(y_true_1d, y_pred_2d)
    expected_1d = K.constant([1.0, 1.0, 1.0], dtype='float32')
    
    # Test case 2: y_true shape (batch_size, 1), y_pred shape (batch_size, num_classes)
    y_true_2d = K.constant([[0], [1], [2]], dtype='int32')
    y_pred_2d = K.constant([[0.9, 0.1, 0.0],
                           [0.1, 0.8, 0.1], 
                           [0.2, 0.2, 0.6]], dtype='float32')
    
    result_2d = sparse_categorical_accuracy(y_true_2d, y_pred_2d)
    expected_2d = K.constant([1.0, 1.0, 1.0], dtype='float32')
    
    # Test case 3: Edge case with wrong predictions
    y_true_wrong = K.constant([2, 0, 1], dtype='int32')
    y_pred_wrong = K.constant([[0.9, 0.1, 0.0],
                              [0.1, 0.8, 0.1], 
                              [0.2, 0.2, 0.6]], dtype='float32')
    
    result_wrong = sparse_categorical_accuracy(y_true_wrong, y_pred_wrong)
    expected_wrong = K.constant([0.0, 0.0, 0.0], dtype='float32')
    
    # Test case 4: Original behavior test - what happens with K.max instead of K.flatten
    def original_sparse_categorical_accuracy(y_true, y_pred):
        return K.cast(K.equal(K.max(y_true, axis=-1),
                              K.cast(K.argmax(y_pred, axis=-1), K.floatx())),
                      K.floatx())
    
    # This should show the bug - K.max on 2D y_true gives wrong results
    original_result_2d = original_sparse_categorical_accuracy(y_true_2d, y_pred_2d)
    
    with tf.Session() as sess:
        # Evaluate results
        result_1d_val = sess.run(result_1d)
        expected_1d_val = sess.run(expected_1d)
        
        result_2d_val = sess.run(result_2d)
        expected_2d_val = sess.run(expected_2d)
        
        result_wrong_val = sess.run(result_wrong)
        expected_wrong_val = sess.run(expected_wrong)
        
        original_result_2d_val = sess.run(original_result_2d)
        
        # Assertions
        np.testing.assert_array_equal(result_1d_val, expected_1d_val, 
                                    "1D y_true case should work correctly")
        
        np.testing.assert_array_equal(result_2d_val, expected_2d_val, 
                                    "2D y_true case should work correctly after fix")
        
        np.testing.assert_array_equal(result_wrong_val, expected_wrong_val, 
                                    "Wrong predictions should return 0.0")
        
        # This assertion should fail with the original code, demonstrating the bug
        try:
            np.testing.assert_array_equal(original_result_2d_val, expected_2d_val)
            print("Original code unexpectedly passed - bug may not be present")
        except AssertionError:
            print("Original code failed as expected - bug confirmed")
            print(f"Original result: {original_result_2d_val}")
            print(f"Expected result: {expected_2d_val}")

if __name__ == '__main__':
    test_sparse_categorical_accuracy()