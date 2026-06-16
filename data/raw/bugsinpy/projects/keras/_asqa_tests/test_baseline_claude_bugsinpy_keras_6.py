import numpy as np
import tensorflow as tf
from keras import backend as K
from keras.engine.training_utils import weighted_masked_objective
from keras.losses import mean_squared_error
import pytest


def test_weighted_masked_objective_zero_mask():
    """Test that weighted_masked_objective handles zero masks without division by zero."""
    
    # Create a masked objective function
    masked_mse = weighted_masked_objective(mean_squared_error)
    
    # Test case 1: All mask values are zero (should not cause division by zero)
    y_true = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    y_pred = tf.constant([[1.1, 2.1, 3.1], [4.1, 5.1, 6.1]])
    mask = tf.constant([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])  # All zeros
    
    # This should not raise an exception and should return a finite value
    result = masked_mse(y_true, y_pred, sample_weight=mask)
    assert tf.math.is_finite(result), "Result should be finite when mask is all zeros"
    
    # Test case 2: Mixed mask with some zeros
    mask_mixed = tf.constant([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    result_mixed = masked_mse(y_true, y_pred, sample_weight=mask_mixed)
    assert tf.math.is_finite(result_mixed), "Result should be finite with mixed mask"
    
    # Test case 3: Very small mask values (near zero)
    mask_small = tf.constant([[1e-10, 1e-10, 1e-10], [1e-10, 1e-10, 1e-10]])
    result_small = masked_mse(y_true, y_pred, sample_weight=mask_small)
    assert tf.math.is_finite(result_small), "Result should be finite with very small mask values"
    
    # Test case 4: Normal mask (should work as before)
    mask_normal = tf.constant([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    result_normal = masked_mse(y_true, y_pred, sample_weight=mask_normal)
    assert tf.math.is_finite(result_normal), "Result should be finite with normal mask"


def test_weighted_masked_objective_division_by_zero_original():
    """Test that demonstrates the division by zero issue in the original code."""
    
    # Simulate the original behavior without epsilon
    def original_weighted_masked_objective(fn):
        def weighted(y_true, y_pred, weights, mask=None):
            score_array = fn(y_true, y_pred)
            if mask is not None:
                mask = tf.cast(mask, dtype=score_array.dtype)
                score_array *= mask
                # Original problematic line: division without epsilon
                score_array /= K.mean(mask)  # This can cause division by zero
            if weights is not None:
                score_array *= weights
            return K.mean(score_array)
        return weighted
    
    original_masked_mse = original_weighted_masked_objective(mean_squared_error)
    
    y_true = tf.constant([[1.0, 2.0]])
    y_pred = tf.constant([[1.1, 2.1]])
    mask = tf.constant([[0.0, 0.0]])  # All zeros - mean will be 0
    
    # This should demonstrate the division by zero issue
    with pytest.raises((tf.errors.InvalidArgumentError, ZeroDivisionError)) or \
         tf.debugging.assert_all_finite:
        result = original_masked_mse(y_true, y_pred, weights=None, mask=mask)
        # If no exception, check if result contains inf/nan
        if not tf.math.is_finite(result):
            raise ValueError("Division by zero produced non-finite result")


def test_epsilon_prevents_division_by_zero():
    """Test that adding epsilon prevents division by zero."""
    
    # Test the mathematical behavior
    zero_tensor = tf.constant(0.0)
    epsilon = K.epsilon()
    
    # Without epsilon: division by zero
    with pytest.raises(tf.errors.InvalidArgumentError):
        result = tf.constant(1.0) / zero_tensor
    
    # With epsilon: should work
    result_with_epsilon = tf.constant(1.0) / (zero_tensor + epsilon)
    assert tf.math.is_finite(result_with_epsilon), "Division with epsilon should be finite"
    assert result_with_epsilon > 0, "Result should be positive"


if __name__ == "__main__":
    test_weighted_masked_objective_zero_mask()
    test_epsilon_prevents_division_by_zero()
    print("All tests passed!")