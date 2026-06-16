import numpy as np
import pytest
from keras.engine import training_utils
import warnings

def test_standardize_weights_sample_and_class_weight_multiplication():
    y = np.array([[0, 1], [1, 0], [0, 1]])  # 3 samples, 2 classes (one-hot)
    sample_weight = np.array([1.0, 2.0, 3.0])
    class_weight = {0: 0.5, 1: 2.0}

    # Expected class weights for y: classes are [1, 0, 1]
    expected_class_weights = np.array([2.0, 0.5, 2.0])
    expected_combined = sample_weight * expected_class_weights

    # Call the function
    weights = training_utils.standardize_weights(y, sample_weight=sample_weight, class_weight=class_weight)

    # Check that weights are multiplied elementwise
    np.testing.assert_allclose(weights, expected_combined)


def test_standardize_weights_warns_if_class_weight_missing_class():
    y = np.array([0, 1, 2])
    class_weight = {0: 1.0, 1: 2.0}  # missing class 2

    with pytest.raises(ValueError) as e:
        training_utils.standardize_weights(y, class_weight=class_weight)
    assert 'exist in the data but not in `class_weight`' in str(e.value)


def test_standardize_weights_only_sample_weight():
    y = np.array([0, 1, 2])
    sample_weight = np.array([1.0, 2.0, 3.0])
    weights = training_utils.standardize_weights(y, sample_weight=sample_weight)
    np.testing.assert_allclose(weights, sample_weight)


def test_standardize_weights_only_class_weight():
    y = np.array([0, 1, 0])
    class_weight = {0: 0.5, 1: 2.0}
    expected = np.array([0.5, 2.0, 0.5])
    weights = training_utils.standardize_weights(y, class_weight=class_weight)
    np.testing.assert_allclose(weights, expected)


def test_standardize_weights_default_weights():
    y = np.array([[0, 1], [1, 0]])
    weights = training_utils.standardize_weights(y)
    assert weights.shape == (2,)
    assert np.all(weights == 1.0)

if __name__ == '__main__':
    pytest.main([__file__])
