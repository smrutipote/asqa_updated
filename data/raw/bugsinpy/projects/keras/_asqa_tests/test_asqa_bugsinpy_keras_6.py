import numpy as np
import tensorflow as tf
from keras import backend as K
from keras.engine.training_utils import weighted_masked_objective
from keras.losses import mean_squared_error
import pytest


def test_weighted_masked_objective_division_by_zero():
    """Test that weighted_masked_objective handles all-zero masks without division by zero"""
    
    # Create a wrapped loss function
    wrapped_mse = weighted_masked_objective(mean_squared_error)
    
    # Create test data
    y_true = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=tf.float32)
    y_pred = tf.constant([[1.1, 2.1, 3.1], [4.1, 5.1, 6.1]], dtype=tf.float32)
    
    # Create an all-zero mask (this should trigger the bug in the original code)
    sample_weight = tf.constant([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=tf.float32)
    
    # This should not raise a division by zero error or return NaN/Inf
    result = wrapped_mse(y_true, y_pred, sample_weight=sample_weight)
    
    # The result should be finite (not NaN or Inf)
    assert tf.math.is_finite(result).numpy(), f"Result should be finite, got {result.numpy()}"
    
    # With all-zero mask, the loss should be zero
    assert result.numpy() == 0.0, f"Expected 0.0 with all-zero mask, got {result.numpy()}"


def test_weighted_masked_objective_partial_zero_mask():
    """Test weighted_masked_objective with partially zero mask"""
    
    wrapped_mse = weighted_masked_objective(mean_squared_error)
    
    y_true = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=tf.float32)
    y_pred = tf.constant([[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]], dtype=tf.float32)
    
    # Mask with some zeros
    sample_weight = tf.constant([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=tf.float32)
    
    result = wrapped_mse(y_true, y_pred, sample_weight=sample_weight)
    
    # Should be finite
    assert tf.math.is_finite(result).numpy(), f"Result should be finite, got {result.numpy()}"
    
    # Should be positive since there are prediction errors
    assert result.numpy() > 0.0, f"Expected positive loss, got {result.numpy()}"


def test_weighted_masked_objective_very_small_mask_mean():
    """Test with mask that has very small mean (close to zero)"""
    
    wrapped_mse = weighted_masked_objective(mean_squared_error)
    
    y_true = tf.constant([[1.0] * 1000], dtype=tf.float32)
    y_pred = tf.constant([[2.0] * 1000], dtype=tf.float32)
    
    # Create mask with very small values that sum to near zero
    mask_values = [1e-10] * 999 + [0.0]
    sample_weight = tf.constant([mask_values], dtype=tf.float32)
    
    result = wrapped_mse(y_true, y_pred, sample_weight=sample_weight)
    
    # Should not be NaN or Inf
    assert tf.math.is_finite(result).numpy(), f"Result should be finite, got {result.numpy()}"
    
    # Should be a reasonable value, not extremely large
    assert result.numpy() < 1e10, f"Result should not be extremely large, got {result.numpy()}"