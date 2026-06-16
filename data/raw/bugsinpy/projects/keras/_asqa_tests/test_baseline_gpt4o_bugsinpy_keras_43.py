import numpy as np
from keras.utils import np_utils
import unittest

class TestToCategorical(unittest.TestCase):
    def test_to_categorical_with_last_dim_one(self):
        # Input with last dimension 1, e.g. shape (3, 1)
        y = np.array([[0], [1], [2]])
        cat = np_utils.to_categorical(y)
        expected = np.array([[1., 0., 0.],
                             [0., 1., 0.],
                             [0., 0., 1.]])
        np.testing.assert_array_equal(cat, expected)

    def test_to_categorical_without_last_dim_one(self):
        # Input with shape (3,)
        y = np.array([0, 1, 2])
        cat = np_utils.to_categorical(y)
        expected = np.array([[1., 0., 0.],
                             [0., 1., 0.],
                             [0., 0., 1.]])
        np.testing.assert_array_equal(cat, expected)

    def test_to_categorical_scalar(self):
        # Scalar input
        y = np.array(1)
        cat = np_utils.to_categorical(y)
        expected = np.array([[0., 1.]])
        np.testing.assert_array_equal(cat, expected)

    def test_to_categorical_2d(self):
        # 2D input with last dim > 1
        y = np.array([[0, 1], [1, 0]])
        with self.assertRaises(ValueError):
            np_utils.to_categorical(y)

if __name__ == '__main__':
    unittest.main()
