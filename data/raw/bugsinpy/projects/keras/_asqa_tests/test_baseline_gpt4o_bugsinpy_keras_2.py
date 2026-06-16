import numpy as np
from keras.backend.numpy_backend import in_top_k

def test_in_top_k():
    # Simple test case
    predictions = np.array([[0.1, 0.9, 0.0],
                            [0.8, 0.1, 0.1],
                            [0.2, 0.2, 0.6]])
    targets = np.array([1, 0, 2])
    k = 1
    # For k=1, check if target is the top prediction
    result = in_top_k(predictions, targets, k)
    expected = np.array([True, True, True])
    assert np.array_equal(result, expected), f"Expected {expected}, got {result}"

    # Test with k=2
    k = 2
    result = in_top_k(predictions, targets, k)
    expected = np.array([True, True, True])
    assert np.array_equal(result, expected), f"Expected {expected}, got {result}"

    # Test with k=1 and a target not in top 1
    targets = np.array([0, 1, 0])
    k = 1
    result = in_top_k(predictions, targets, k)
    expected = np.array([False, False, False])
    assert np.array_equal(result, expected), f"Expected {expected}, got {result}"

    # Test with 1D predictions (single sample)
    predictions = np.array([0.1, 0.9, 0.0])
    targets = np.array([1])
    k = 1
    try:
        result = in_top_k(predictions, targets, k)
        assert False, "Expected an error due to 1D predictions"
    except IndexError:
        pass  # Expected

if __name__ == '__main__':
    test_in_top_k()
    print("All tests passed.")
