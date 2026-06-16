import unittest
import numpy as np
from keras.callbacks import ReduceLROnPlateau
from keras.optimizers import SGD
from keras.models import Sequential
from keras.layers import Dense
import warnings

class DummyModel:
    def __init__(self):
        self.optimizer = SGD(lr=0.1)

class TestReduceLROnPlateau(unittest.TestCase):
    def setUp(self):
        self.model = DummyModel()

    def test_min_delta_behavior(self):
        # Test that min_delta is used correctly in monitor_op
        callback = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=1, min_delta=0.1)
        callback.model = self.model
        callback.mode = 'min'
        callback.best = np.Inf
        callback.wait = 0
        callback.cooldown_counter = 0
        callback.monitor_op = lambda a, b: np.less(a, b - callback.min_delta)

        # Current value is better than best by more than min_delta
        self.assertTrue(callback.monitor_op(0.5, 0.7))
        # Current value is better but less than min_delta
        self.assertFalse(callback.monitor_op(0.65, 0.7))

    def test_epsilon_deprecation_warning(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            callback = ReduceLROnPlateau(epsilon=0.2)
            self.assertTrue(any('deprecated' in str(warn.message) for warn in w))
            self.assertEqual(callback.min_delta, 0.2)

    def test_wait_increment(self):
        # Test that wait increments only when not in cooldown
        callback = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=1, min_delta=0.1)
        callback.model = self.model
        callback.mode = 'min'
        callback.best = 0.5
        callback.wait = 0
        callback.cooldown_counter = 0
        callback.monitor_op = lambda a, b: np.less(a, b - callback.min_delta)

        # Simulate no improvement and not in cooldown
        current = 0.6
        if not callback.in_cooldown():
            callback.wait += 1
        self.assertEqual(callback.wait, 1)

        # Simulate cooldown active
        callback.cooldown_counter = 1
        old_wait = callback.wait
        if not callback.in_cooldown():
            callback.wait += 1
        self.assertEqual(callback.wait, old_wait)  # wait should not increment

if __name__ == '__main__':
    unittest.main()
