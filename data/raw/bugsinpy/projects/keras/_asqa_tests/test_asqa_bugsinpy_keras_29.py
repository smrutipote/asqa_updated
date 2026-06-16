import pytest
import numpy as np
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense
from keras.metrics import Mean
from keras import backend as K


def test_stateful_metric_functions_not_initialized():
    """Test that stateful_metric_functions is properly initialized when compiling a model."""
    model = Sequential([Dense(1, input_shape=(1,))])
    
    # Before compilation, stateful_metric_functions should not exist
    assert not hasattr(model, 'stateful_metric_functions')
    
    # Compile with a stateful metric
    stateful_metric = Mean(name='custom_mean')
    model.compile(optimizer='adam', loss='mse', metrics=[stateful_metric])
    
    # After compilation, stateful_metric_functions should exist but may be empty
    # if the metric wasn't properly added to it
    try:
        model.stateful_metric_functions
    except AttributeError:
        # This will fail if the attribute wasn't initialized in compile()
        assert False, "stateful_metric_functions attribute not initialized"


def test_reset_states_with_uninitialized_stateful_metric_functions():
    """Test that reset_states fails when stateful_metric_functions is not properly populated."""
    model = Sequential([Dense(1, input_shape=(1,))])
    
    # Create a custom stateful metric
    class CustomStatefulMetric(tf.keras.metrics.Metric):
        def __init__(self, name='custom_stateful', **kwargs):
            super().__init__(name=name, **kwargs)
            self.total = self.add_weight(name='total', initializer='zeros')
            self.count = self.add_weight(name='count', initializer='zeros')
            
        def update_state(self, y_true, y_pred, sample_weight=None):
            self.total.assign_add(tf.reduce_sum(y_pred))
            self.count.assign_add(tf.cast(tf.size(y_pred), tf.float32))
            
        def result(self):
            return self.total / self.count
            
        def reset_states(self):
            self.total.assign(0.0)
            self.count.assign(0.0)
    
    custom_metric = CustomStatefulMetric()
    model.compile(optimizer='adam', loss='mse', metrics=[custom_metric])
    
    # Generate some dummy data
    x = np.random.random((10, 1))
    y = np.random.random((10, 1))
    
    # This should fail if stateful_metric_functions is empty but the code
    # tries to iterate over it to reset states
    try:
        model.fit(x, y, epochs=1, verbose=0)
        # If we get here, check if the metric was actually reset
        # The bug would be that stateful metrics aren't being reset properly
        assert len(model.stateful_metric_functions) > 0, "Stateful metric functions list is empty"
    except AttributeError as e:
        if 'stateful_metric_functions' in str(e):
            assert False, f"stateful_metric_functions not properly initialized: {e}"
        else:
            raise


def test_evaluate_with_missing_stateful_metric_functions():
    """Test that evaluate fails when trying to reset states of untracked stateful metrics."""
    model = Sequential([Dense(1, input_shape=(1,))])
    
    # Use built-in Mean metric which is stateful
    model.compile(optimizer='adam', loss='mse', metrics=[Mean(name='mean_metric')])
    
    # Generate dummy data
    x = np.random.random((10, 1))
    y = np.random.random((10, 1))
    
    # Train briefly to populate metrics
    model.fit(x, y, epochs=1, verbose=0)
    
    # This should expose the bug if stateful_metric_functions is empty
    # but the code tries to iterate over it
    try:
        model.evaluate(x, y, verbose=0)
        # Check that stateful metrics were properly tracked
        if hasattr(model, 'stateful_metric_functions'):
            assert len(model.stateful_metric_functions) > 0, "No stateful metrics tracked despite using Mean metric"
    except AttributeError as e:
        if 'stateful_metric_functions' in str(e):
            assert False, f"stateful_metric_functions attribute missing during evaluate: {e}"
        else:
            raise


def test_fit_generator_with_empty_stateful_metric_functions():
    """Test that fit_generator fails when stateful_metric_functions is not properly maintained."""
    model = Sequential([Dense(1, input_shape=(1,))])
    
    def data_generator():
        while True:
            x = np.random.random((5, 1))
            y = np.random.random((5, 1))
            yield x, y
    
    # Compile with a stateful metric
    model.compile(optimizer='adam', loss='mse', metrics=[Mean(name='generator_mean')])
    
    # This should fail if stateful_metric_functions is not properly populated
    try:
        model.fit_generator(data_generator(), steps_per_epoch=2, epochs=1, verbose=0)
        # Verify the stateful metrics were tracked
        if hasattr(model, 'stateful_metric_functions'):
            assert len(model.stateful_metric_functions) > 0, "Stateful metrics not tracked in fit_generator"
    except AttributeError as e:
        if 'stateful_metric_functions' in str(e):
            assert False, f"stateful_metric_functions not available in fit_generator: {e}"
        else:
            raise