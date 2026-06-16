import numpy as np
import pytest
from keras.engine.training_utils import standardize_weights
from keras import backend as K


def test_sample_weight_and_class_weight_multiplication():
    """Test that sample_weight and class_weight are properly multiplied together."""
    # Create simple binary classification targets
    y = np.array([[1, 0], [0, 1], [1, 0], [0, 1]])
    
    # Define sample weights
    sample_weight = np.array([2.0, 3.0, 4.0, 5.0])
    
    # Define class weights
    class_weight = {0: 1.5, 1: 2.5}
    
    # Get the standardized weights
    result = standardize_weights(y, sample_weight=sample_weight, class_weight=class_weight)
    
    # Expected: sample_weight * class_weight for each sample
    # Sample 0: class 0 (argmax of [1,0]), weight = 2.0 * 1.5 = 3.0
    # Sample 1: class 1 (argmax of [0,1]), weight = 3.0 * 2.5 = 7.5
    # Sample 2: class 0 (argmax of [1,0]), weight = 4.0 * 1.5 = 6.0
    # Sample 3: class 1 (argmax of [0,1]), weight = 5.0 * 2.5 = 12.5
    expected = np.array([3.0, 7.5, 6.0, 12.5])
    
    np.testing.assert_array_almost_equal(result, expected)


def test_class_weight_with_1d_targets():
    """Test class_weight handling with 1D targets."""
    y = np.array([0, 1, 0, 1])
    class_weight = {0: 2.0, 1: 3.0}
    
    result = standardize_weights(y, class_weight=class_weight)
    expected = np.array([2.0, 3.0, 2.0, 3.0])
    
    np.testing.assert_array_almost_equal(result, expected)


def test_class_weight_with_2d_single_column_targets():
    """Test class_weight handling with 2D single column targets."""
    y = np.array([[0], [1], [0], [1]])
    class_weight = {0: 2.0, 1: 3.0}
    
    result = standardize_weights(y, class_weight=class_weight)
    expected = np.array([2.0, 3.0, 2.0, 3.0])
    
    np.testing.assert_array_almost_equal(result, expected)


def test_missing_class_in_class_weight():
    """Test that missing classes in class_weight raise ValueError."""
    y = np.array([0, 1, 2])  # Class 2 is missing from class_weight
    class_weight = {0: 1.0, 1: 2.0}  # Missing class 2
    
    with pytest.raises(ValueError, match="The classes .* exist in the data but not in"):
        standardize_weights(y, class_weight=class_weight)


def test_sample_weight_only():
    """Test that sample_weight alone works correctly."""
    y = np.array([[1, 0], [0, 1]])
    sample_weight = np.array([2.0, 3.0])
    
    result = standardize_weights(y, sample_weight=sample_weight)
    expected = np.array([2.0, 3.0])
    
    np.testing.assert_array_almost_equal(result, expected)


def test_class_weight_only():
    """Test that class_weight alone works correctly."""
    y = np.array([[1, 0], [0, 1]])
    class_weight = {0: 1.5, 1: 2.5}
    
    result = standardize_weights(y, class_weight=class_weight)
    expected = np.array([1.5, 2.5])  # class 0, class 1
    
    np.testing.assert_array_almost_equal(result, expected)


def test_no_weights_default_ones():
    """Test that default weights are ones when no weights provided."""
    y = np.array([[1, 0], [0, 1]])
    
    result = standardize_weights(y)
    expected = np.ones((2,), dtype=K.floatx())
    
    np.testing.assert_array_almost_equal(result, expected)


def test_sample_weight_mode_temporal():
    """Test sample_weight_mode='temporal' returns correct shape."""
    y = np.array([[[1, 0]], [[0, 1]]])  # Shape (2, 1, 2)
    
    result = standardize_weights(y, sample_weight_mode='temporal')
    expected_shape = (2, 1)  # (batch_size, timesteps)
    
    assert result.shape == expected_shape
    np.testing.assert_array_almost_equal(result, np.ones(expected_shape, dtype=K.floatx()))


def test_class_weight_3d_targets_raises_error():
    """Test that class_weight with 3D+ targets raises ValueError."""
    y = np.array([[[1, 0]], [[0, 1]]])  # 3D targets
    class_weight = {0: 1.0, 1: 2.0}
    
    with pytest.raises(ValueError, match="`class_weight` not supported for 3\\+ dimensional targets"):
        standardize_weights(y, class_weight=class_weight)