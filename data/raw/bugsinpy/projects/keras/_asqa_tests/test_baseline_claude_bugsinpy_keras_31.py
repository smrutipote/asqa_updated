import tensorflow as tf
import numpy as np
from keras.backend.tensorflow_backend import ctc_batch_cost

def test_ctc_batch_cost_squeeze_axis():
    """Test that ctc_batch_cost correctly handles multi-dimensional length tensors."""
    
    # Test case 1: Normal case with 1D length tensors (should work before and after fix)
    batch_size = 2
    max_time = 5
    num_classes = 3
    
    y_true = tf.constant([[1, 2, 0], [2, 1, 0]], dtype=tf.int32)
    y_pred = tf.constant(np.random.random((batch_size, max_time, num_classes)), dtype=tf.float32)
    input_length = tf.constant([5, 4], dtype=tf.int32)  # 1D tensor
    label_length = tf.constant([2, 2], dtype=tf.int32)  # 1D tensor
    
    # This should work in both versions
    result1 = ctc_batch_cost(y_true, y_pred, input_length, label_length)
    assert result1.shape == (batch_size,)
    
    # Test case 2: Length tensors with extra dimensions (exposes the bug)
    # Before fix: tf.squeeze() without axis would remove ALL size-1 dimensions
    # After fix: tf.squeeze(axis=-1) only removes the last dimension if it's size 1
    
    # Create length tensors with shape (batch_size, 1) - common in real usage
    input_length_2d = tf.constant([[5], [4]], dtype=tf.int32)  # Shape: (2, 1)
    label_length_2d = tf.constant([[2], [2]], dtype=tf.int32)  # Shape: (2, 1)
    
    # This should work with the fix
    result2 = ctc_batch_cost(y_true, y_pred, input_length_2d, label_length_2d)
    assert result2.shape == (batch_size,)
    
    # Test case 3: Edge case with multiple size-1 dimensions (shows the difference)
    # Create tensors with shape (1, batch_size, 1)
    input_length_3d = tf.constant([[[5], [4]]], dtype=tf.int32)  # Shape: (1, 2, 1)
    label_length_3d = tf.constant([[[2], [2]]], dtype=tf.int32)  # Shape: (1, 2, 1)
    
    # Before fix: tf.squeeze() would remove both size-1 dims, resulting in shape (2,)
    # After fix: tf.squeeze(axis=-1) only removes last dim, resulting in shape (1, 2)
    # This would cause a shape mismatch error in the original version
    
    try:
        result3 = ctc_batch_cost(y_true, y_pred, input_length_3d, label_length_3d)
        # If we get here, the fix is working correctly
        print("Test passed: Multi-dimensional length tensors handled correctly")
    except Exception as e:
        print(f"Test failed with error: {e}")
        raise
    
    # Test case 4: Verify the squeezed tensors have correct shape
    with tf.Session() as sess:
        # Test the squeeze behavior directly
        test_tensor = tf.constant([[[1], [2]]], dtype=tf.int32)  # Shape: (1, 2, 1)
        
        # Old behavior: squeeze all dimensions
        old_squeeze = tf.squeeze(test_tensor)
        old_result = sess.run(old_squeeze)
        assert old_result.shape == (2,), f"Old squeeze shape: {old_result.shape}"
        
        # New behavior: squeeze only last dimension
        new_squeeze = tf.squeeze(test_tensor, axis=-1)
        new_result = sess.run(new_squeeze)
        assert new_result.shape == (1, 2), f"New squeeze shape: {new_result.shape}"
        
        print("Squeeze behavior test passed")

if __name__ == "__main__":
    test_ctc_batch_cost_squeeze_axis()