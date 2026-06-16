import unittest
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

class StatefulMetric(layers.Layer):
    def __init__(self, name=None):
        super(StatefulMetric, self).__init__(name=name)
        self.stateful = True
        self.total = self.add_weight(name='total', initializer='zeros')
        self.count = self.add_weight(name='count', initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        values = tf.reduce_sum(y_pred)
        self.total.assign_add(values)
        self.count.assign_add(tf.cast(tf.size(y_pred), tf.float32))

    def result(self):
        return self.total / (self.count + 1e-7)

    def reset_states(self):
        self.total.assign(0.0)
        self.count.assign(0.0)

    def call(self, inputs):
        # inputs is a tuple (y_true, y_pred)
        y_true, y_pred = inputs
        self.update_state(y_true, y_pred)
        return self.result()

class TestStatefulMetricIntegration(unittest.TestCase):
    def test_stateful_metric_reset_and_update(self):
        # Create a simple model
        inputs = keras.Input(shape=(1,))
        outputs = layers.Dense(1, kernel_initializer='ones', use_bias=False)(inputs)
        model = keras.Model(inputs, outputs)

        # Instantiate the stateful metric
        stateful_metric = StatefulMetric(name='stateful_metric')

        # Compile model with the stateful metric
        model.compile(
            optimizer='sgd',
            loss='mse',
            metrics=[stateful_metric]
        )

        # Prepare dummy data
        x = np.array([[1.0], [2.0], [3.0], [4.0]])
        y = np.array([[2.0], [4.0], [6.0], [8.0]])

        # Train for 2 epochs
        history = model.fit(x, y, epochs=2, batch_size=2, verbose=0)

        # Check that the metric was reset between epochs by comparing metric values
        metric_values = history.history['stateful_metric']
        self.assertEqual(len(metric_values), 2)
        # The metric value should not be cumulative across epochs
        self.assertNotEqual(metric_values[0], metric_values[1])

        # Also test evaluate resets metric states
        eval_results = model.evaluate(x, y, batch_size=2, verbose=0)
        # The metric value from evaluate should be a float
        self.assertIsInstance(eval_results[1], float)

if __name__ == '__main__':
    unittest.main()
