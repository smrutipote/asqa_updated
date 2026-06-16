import numpy as np
import tensorflow as tf
import pytest
from keras.backend.tensorflow_backend import ctc_batch_cost

def test_ctc_batch_cost_with_multidimensional_lengths():
    """Test that ctc_batch_cost handles multi-dimensional length tensors correctly."""
    # Create test data
    batch_size = 2
    max_time_steps = 10
    num_classes = 5
    max_label_length = 3
    
    # Create y_pred with shape (batch_size, max_time_steps, num_classes)
    y_pred = tf.constant(np.random.uniform(0.1, 0.9, (batch_size, max_time_steps, num_classes)), dtype=tf.float32)
    
    # Create y_true (dense labels)
    y_true = tf.constant([[1, 2, 0], [2, 1, 3]], dtype=tf.int32)
    
    # Create input_length and label_length with extra dimensions
    # This simulates the bug scenario where these tensors have shape (batch_size, 1) instead of (batch_size,)
    input_length = tf.constant([[8], [6]], dtype=tf.int32)  # Shape: (2, 1)
    label_length = tf.constant([[2], [3]], dtype=tf.int32)  # Shape: (2, 1)
    
    # This should work with the fix (axis=-1 specified)
    # But would fail with the old code (no axis specified, squeezes all dimensions)
    try:
        result = ctc_batch_cost(y_true, y_pred, input_length, label_length)
        # The result should have shape (batch_size,)
        assert result.shape == (batch_size,), f"Expected shape ({batch_size},), got {result.shape}"
        # Values should be finite (not NaN or inf)
        assert tf.reduce_all(tf.math.is_finite(result)), "CTC loss contains non-finite values"
    except Exception as e:
        pytest.fail(f"ctc_batch_cost failed with multi-dimensional length tensors: {e}")

def test_ctc_batch_cost_with_higher_dimensional_lengths():
    """Test edge case with even higher dimensional length tensors."""
    batch_size = 1
    max_time_steps = 5
    num_classes = 3
    
    y_pred = tf.constant(np.random.uniform(0.1, 0.9, (batch_size, max_time_steps, num_classes)), dtype=tf.float32)
    y_true = tf.constant([[1, 2]], dtype=tf.int32)
    
    # Create tensors with shape (1, 1, 1) - this would cause issues with squeeze() without axis
    input_length = tf.constant([[[4]]], dtype=tf.int32)  # Shape: (1, 1, 1)
    label_length = tf.constant([[[2]]], dtype=tf.int32)  # Shape: (1, 1, 1)
    
    try:
        result = ctc_batch_cost(y_true, y_pred, input_length, label_length)
        assert result.shape == (batch_size,), f"Expected shape ({batch_size},), got {result.shape}"
        assert tf.reduce_all(tf.math.is_finite(result)), "CTC loss contains non-finite values"
    except Exception as e:
        pytest.fail(f"ctc_batch_cost failed with higher dimensional length tensors: {e}")

def test_ctc_batch_cost_preserves_batch_dimension():
    """Test that batch dimension is preserved when length tensors have trailing dimensions."""
    batch_size = 3
    max_time_steps = 8
    num_classes = 4
    
    y_pred = tf.constant(np.random.uniform(0.1, 0.9, (batch_size, max_time_steps, num_classes)), dtype=tf.float32)
    y_true = tf.constant([[1, 2, 0], [2, 1, 0], [1, 3, 2]], dtype=tf.int32)
    
    # Length tensors with shape (batch_size, 1)
    input_length = tf.constant([[7], [6], [8]], dtype=tf.int32)
    label_length = tf.constant([[2], [2], [3]], dtype=tf.int32)
    
    result = ctc_batch_cost(y_true, y_pred, input_length, label_length)
    
    # Should maintain batch dimension
    assert result.shape[0] == batch_size, f"Batch dimension lost: expected {batch_size}, got {result.shape[0]}"
    assert len(result.shape) == 1, f"Result should be 1D, got shape {result.shape}"