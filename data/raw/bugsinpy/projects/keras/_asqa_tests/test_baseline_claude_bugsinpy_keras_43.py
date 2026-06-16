import numpy as np
import pytest
from keras.utils.np_utils import to_categorical


def test_to_categorical_basic():
    """Test basic functionality of to_categorical."""
    y = [0, 1, 2, 0, 1]
    result = to_categorical(y, num_classes=3)
    expected = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0]])
    np.testing.assert_array_equal(result, expected)


def test_to_categorical_with_column_vector():
    """Test to_categorical with column vector input (shape (n, 1))."""
    # This is the case that exposes the bug
    y = np.array([[0], [1], [2], [0], [1]])  # Shape (5, 1)
    result = to_categorical(y, num_classes=3)
    expected = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0]])
    np.testing.assert_array_equal(result, expected)
    assert result.shape == (5, 3)


def test_to_categorical_with_2d_array():
    """Test to_categorical with 2D array input (shape (m, n) where n > 1)."""
    y = np.array([[0, 1], [1, 2], [2, 0]])
    result = to_categorical(y, num_classes=3)
    # Should flatten to [0, 1, 1, 2, 2, 0] then convert
    expected_flat = [0, 1, 1, 2, 2, 0]
    expected = to_categorical(expected_flat, num_classes=3)
    np.testing.assert_array_equal(result, expected)
    assert result.shape == (6, 3)


def test_to_categorical_with_3d_array_last_dim_1():
    """Test to_categorical with 3D array where last dimension is 1."""
    y = np.array([[[0], [1]], [[2], [0]]])  # Shape (2, 2, 1)
    result = to_categorical(y, num_classes=3)
    expected_flat = [0, 1, 2, 0]
    expected = to_categorical(expected_flat, num_classes=3)
    np.testing.assert_array_equal(result, expected)
    assert result.shape == (4, 3)


def test_to_categorical_with_3d_array_last_dim_not_1():
    """Test to_categorical with 3D array where last dimension is not 1."""
    y = np.array([[[0, 1], [1, 2]], [[2, 0], [1, 1]]])  # Shape (2, 2, 2)
    result = to_categorical(y, num_classes=3)
    expected_flat = [0, 1, 1, 2, 2, 0, 1, 1]
    expected = to_categorical(expected_flat, num_classes=3)
    np.testing.assert_array_equal(result, expected)
    assert result.shape == (8, 3)


def test_to_categorical_empty_array():
    """Test to_categorical with empty array."""
    y = np.array([])
    result = to_categorical(y, num_classes=3)
    expected = np.zeros((0, 3))
    np.testing.assert_array_equal(result, expected)
    assert result.shape == (0, 3)


def test_to_categorical_scalar():
    """Test to_categorical with scalar input."""
    y = 2
    result = to_categorical(y, num_classes=4)
    expected = np.array([[0, 0, 1, 0]])
    np.testing.assert_array_equal(result, expected)
    assert result.shape == (1, 4)


if __name__ == '__main__':
    test_to_categorical_basic()
    test_to_categorical_with_column_vector()
    test_to_categorical_with_2d_array()
    test_to_categorical_with_3d_array_last_dim_1()
    test_to_categorical_with_3d_array_last_dim_not_1()
    test_to_categorical_empty_array()
    test_to_categorical_scalar()
    print('All tests passed!')