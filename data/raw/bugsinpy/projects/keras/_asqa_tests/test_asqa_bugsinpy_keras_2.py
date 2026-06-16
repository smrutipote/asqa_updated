import numpy as np
import pytest
from keras.backend.numpy_backend import in_top_k


def test_in_top_k_basic_functionality():
    predictions = np.array([[0.1, 0.9, 0.3], [0.8, 0.2, 0.4]])
    targets = np.array([1, 0])
    k = 2
    result = in_top_k(predictions, targets, k)
    expected = np.array([True, True])
    assert np.array_equal(result, expected)


def test_in_top_k_single_sample():
    predictions = np.array([[0.1, 0.9, 0.3, 0.7]])
    targets = np.array([2])
    k = 2
    result = in_top_k(predictions, targets, k)
    expected = np.array([False])
    assert np.array_equal(result, expected)


def test_in_top_k_k_equals_one():
    predictions = np.array([[0.1, 0.9, 0.3], [0.8, 0.2, 0.4]])
    targets = np.array([1, 2])
    k = 1
    result = in_top_k(predictions, targets, k)
    expected = np.array([True, False])
    assert np.array_equal(result, expected)


def test_in_top_k_all_classes():
    predictions = np.array([[0.1, 0.9, 0.3], [0.8, 0.2, 0.4]])
    targets = np.array([0, 1])
    k = 3
    result = in_top_k(predictions, targets, k)
    expected = np.array([True, True])
    assert np.array_equal(result, expected)


def test_in_top_k_edge_case_large_k():
    predictions = np.array([[0.1, 0.9, 0.3]])
    targets = np.array([0])
    k = 5
    result = in_top_k(predictions, targets, k)
    expected = np.array([True])
    assert np.array_equal(result, expected)


def test_in_top_k_negative_predictions():
    predictions = np.array([[-0.5, 0.2, -0.1], [0.1, -0.3, 0.4]])
    targets = np.array([1, 2])
    k = 2
    result = in_top_k(predictions, targets, k)
    expected = np.array([True, True])
    assert np.array_equal(result, expected)


def test_in_top_k_identical_predictions():
    predictions = np.array([[0.5, 0.5, 0.5], [0.3, 0.3, 0.3]])
    targets = np.array([0, 1])
    k = 2
    result = in_top_k(predictions, targets, k)
    expected = np.array([True, True])
    assert np.array_equal(result, expected)


def test_in_top_k_batch_dimension_mismatch():
    predictions = np.array([[0.1, 0.9, 0.3], [0.8, 0.2, 0.4], [0.5, 0.6, 0.7]])
    targets = np.array([1, 0])
    k = 2
    with pytest.raises(IndexError):
        in_top_k(predictions, targets, k)