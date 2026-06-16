import unittest
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping

class TestEarlyStoppingRestoreBestWeights(unittest.TestCase):
    def test_restore_best_weights(self):
        # Create a simple model
        model = Sequential([
            Dense(10, activation='relu', input_shape=(5,)),
            Dense(1, activation='linear')
        ])
        model.compile(optimizer='adam', loss='mse')

        # Generate dummy data
        x = np.random.random((100, 5))
        y = np.random.random((100, 1))

        # Use EarlyStopping with restore_best_weights=True
        early_stopping = EarlyStopping(monitor='loss', patience=2, verbose=1, restore_best_weights=True)

        # Train the model
        history = model.fit(x, y, epochs=10, batch_size=10, callbacks=[early_stopping], verbose=0)

        # After training, the model weights should be restored to the best epoch
        # We check that the weights are equal to the best_weights stored in the callback
        # This requires accessing the private attribute best_weights
        self.assertIsNotNone(early_stopping.best_weights, "best_weights should not be None when restore_best_weights=True")

        # Check that model weights equal best_weights
        for w1, w2 in zip(model.get_weights(), early_stopping.best_weights):
            np.testing.assert_allclose(w1, w2, rtol=1e-5, atol=1e-7)

    def test_no_restore_when_flag_false(self):
        model = Sequential([
            Dense(10, activation='relu', input_shape=(5,)),
            Dense(1, activation='linear')
        ])
        model.compile(optimizer='adam', loss='mse')

        x = np.random.random((100, 5))
        y = np.random.random((100, 1))

        early_stopping = EarlyStopping(monitor='loss', patience=2, verbose=1, restore_best_weights=False)

        history = model.fit(x, y, epochs=10, batch_size=10, callbacks=[early_stopping], verbose=0)

        # When restore_best_weights=False, best_weights should remain None
        self.assertIsNone(early_stopping.best_weights, "best_weights should be None when restore_best_weights=False")

if __name__ == '__main__':
    unittest.main()
