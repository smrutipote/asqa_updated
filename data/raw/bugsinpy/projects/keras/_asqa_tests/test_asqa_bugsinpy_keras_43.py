import numpy as np
import pytest
from keras.utils.np_utils import to_categorical


def test_to_categorical_with_single_column_input():
    """Test that to_categorical handles single column input correctly"""
    # Create a column vector input
    y = np.array([[0], [1], [2], [0], [1]])
    
    # Call to_categorical
    result = to_categorical(y, num_classes=3)
    
    # The expected result should be a 2D array with shape (5, 3)
    # Each row should be a one-hot encoded vector
    expected = np.array([
        [1., 0., 0.],
        [0., 1., 0.],
        [0., 0., 1.],
        [1., 0., 0.],
        [0., 1., 0.]
    ])
    
    # Check shape
    assert result.shape == (5, 3), f"Expected shape (5, 3), got {result.shape}"
    
    # Check values
    np.testing.assert_array_equal(result, expected)


def test_to_categorical_with_multidimensional_single_column():
    """Test to_categorical with multidimensional input ending in dimension 1"""
    # Create a 3D array with last dimension = 1
    y = np.array([[[0], [1]], [[2], [0]]])  # shape (2, 2, 1)
    
    result = to_categorical(y, num_classes=3)
    
    # Expected shape should be (2, 2, 3) not (2, 3) due to the bug
    expected_shape = (2, 2, 3)
    
    assert result.shape == expected_shape, f"Expected shape {expected_shape}, got {result.shape}"


def test_to_categorical_preserves_original_dimensions():
    """Test that original input shape is preserved correctly"""
    # Test with 2D input where last dimension is 1
    y_2d = np.array([[0], [1], [2]])  # shape (3, 1)
    result_2d = to_categorical(y_2d, num_classes=3)
    
    # Should preserve the batch dimension
    assert result_2d.shape == (3, 3), f"2D case: expected (3, 3), got {result_2d.shape}"
    
    # Test with 3D input where last dimension is 1  
    y_3d = np.array([[[0], [1]], [[2], [0]]])  # shape (2, 2, 1)
    result_3d = to_categorical(y_3d, num_classes=3)
    
    # Should preserve the first two dimensions
    assert result_3d.shape == (2, 2, 3), f"3D case: expected (2, 2, 3), got {result_3d.shape}"


def test_to_categorical_edge_case_single_element():
    """Test single element with shape (1,) vs (1, 1)"""
    # Single element as 1D array
    y_1d = np.array([2])
    result_1d = to_categorical(y_1d, num_classes=4)
    assert result_1d.shape == (1, 4)
    
    # Single element as 2D array with shape (1, 1)
    y_2d = np.array([[2]])
    result_2d = to_categorical(y_2d, num_classes=4)
    assert result_2d.shape == (1, 4)
    
    # Both should produce the same result
    np.testing.assert_array_equal(result_1d, result_2d)