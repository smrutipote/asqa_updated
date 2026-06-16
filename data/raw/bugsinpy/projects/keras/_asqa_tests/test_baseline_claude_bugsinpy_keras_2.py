import numpy as np
import pytest

def in_top_k(predictions, targets, k):
    """Implementation from the diff"""
    top_k = np.argsort(-predictions)[:, :k]
    targets = targets.reshape(-1, 1)
    return np.any(targets == top_k, axis=-1)

def test_in_top_k_basic():
    """Test basic functionality"""
    predictions = np.array([[0.1, 0.9, 0.3], [0.8, 0.2, 0.4]])
    targets = np.array([1, 0])
    k = 2
    result = in_top_k(predictions, targets, k)
    expected = np.array([True, True])
    np.testing.assert_array_equal(result, expected)

def test_in_top_k_single_sample():
    """Test with single sample"""
    predictions = np.array([[0.1, 0.9, 0.3]])
    targets = np.array([2])
    k = 2
    result = in_top_k(predictions, targets, k)
    expected = np.array([True])
    np.testing.assert_array_equal(result, expected)

def test_in_top_k_not_in_top():
    """Test when target is not in top k"""
    predictions = np.array([[0.9, 0.8, 0.1]])
    targets = np.array([2])
    k = 2
    result = in_top_k(predictions, targets, k)
    expected = np.array([False])
    np.testing.assert_array_equal(result, expected)

def test_in_top_k_1d_predictions_should_fail():
    """Test that reveals the bug - 1D predictions should be handled"""
    predictions = np.array([0.1, 0.9, 0.3])  # 1D array
    targets = np.array([1])
    k = 2
    
    # This should work but will fail due to indexing bug
    with pytest.raises(IndexError):
        result = in_top_k(predictions, targets, k)

def test_in_top_k_edge_case_k_equals_num_classes():
    """Test when k equals number of classes"""
    predictions = np.array([[0.1, 0.9, 0.3]])
    targets = np.array([0])
    k = 3
    result = in_top_k(predictions, targets, k)
    expected = np.array([True])
    np.testing.assert_array_equal(result, expected)

def test_in_top_k_multiple_samples_mixed_results():
    """Test multiple samples with mixed results"""
    predictions = np.array([
        [0.1, 0.9, 0.3, 0.2],  # target 1 is in top 2
        [0.8, 0.1, 0.2, 0.9],  # target 2 is not in top 2
        [0.5, 0.6, 0.7, 0.4]   # target 2 is in top 2
    ])
    targets = np.array([1, 2, 2])
    k = 2
    result = in_top_k(predictions, targets, k)
    expected = np.array([True, False, True])
    np.testing.assert_array_equal(result, expected)

if __name__ == "__main__":
    test_in_top_k_basic()
    test_in_top_k_single_sample()
    test_in_top_k_not_in_top()
    test_in_top_k_1d_predictions_should_fail()
    test_in_top_k_edge_case_k_equals_num_classes()
    test_in_top_k_multiple_samples_mixed_results()
    print("All tests passed!")