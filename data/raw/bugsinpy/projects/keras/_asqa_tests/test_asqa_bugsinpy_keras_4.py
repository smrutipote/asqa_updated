import pytest
import tensorflow as tf
import keras
from keras import backend as K
from keras.optimizers import TFOptimizer
from keras.models import Sequential
from keras.layers import Dense
import numpy as np


def test_tfoptimizer_compute_gradients_with_var_list():
    """Test that TFOptimizer properly handles var_list parameter in compute_gradients"""
    # Create a simple model
    model = Sequential([
        Dense(2, input_shape=(3,), name='dense1'),
        Dense(1, name='dense2')
    ])
    
    # Get model parameters
    params = model.trainable_weights
    
    # Create some dummy data
    x = tf.constant([[1.0, 2.0, 3.0]], dtype=tf.float32)
    y_true = tf.constant([[1.0]], dtype=tf.float32)
    
    # Define loss
    y_pred = model(x)
    loss = tf.reduce_mean(tf.square(y_pred - y_true))
    
    # Create TFOptimizer with SGD
    tf_sgd = tf.train.GradientDescentOptimizer(learning_rate=0.01)
    optimizer = TFOptimizer(tf_sgd)
    
    # Test the compute_gradients call - this should work with var_list parameter
    try:
        grads = tf_sgd.compute_gradients(loss, var_list=params)
        assert len(grads) == len(params)
        # Verify gradients are computed for all parameters
        for grad, var in grads:
            assert grad is not None
            assert var in params
    except TypeError as e:
        if "unexpected keyword argument" in str(e):
            pytest.fail("compute_gradients does not accept var_list parameter")
    
    # Test that the old way (without var_list) also works
    grads_old = tf_sgd.compute_gradients(loss, params)
    assert len(grads_old) == len(params)


def test_tfoptimizer_get_updates_integration():
    """Integration test for TFOptimizer.get_updates method"""
    # Create a simple model
    model = Sequential([
        Dense(1, input_shape=(1,))
    ])
    
    # Compile with TFOptimizer
    tf_adam = tf.train.AdamOptimizer(learning_rate=0.01)
    optimizer = TFOptimizer(tf_adam)
    
    model.compile(optimizer=optimizer, loss='mse')
    
    # Create training data
    x_train = np.array([[1.0], [2.0], [3.0]])
    y_train = np.array([[2.0], [4.0], [6.0]])
    
    # Get initial weights
    initial_weights = model.get_weights()
    
    # Train for one step
    loss_before = model.evaluate(x_train, y_train, verbose=0)
    model.fit(x_train, y_train, epochs=1, verbose=0)
    
    # Check that weights have changed
    final_weights = model.get_weights()
    weights_changed = any(not np.array_equal(w1, w2) for w1, w2 in zip(initial_weights, final_weights))
    assert weights_changed, "Weights should have changed after training"


def test_tfoptimizer_var_list_parameter_compatibility():
    """Test that var_list parameter works correctly in different TensorFlow versions"""
    # Create variables
    var1 = tf.Variable(1.0, name='var1')
    var2 = tf.Variable(2.0, name='var2')
    var3 = tf.Variable(3.0, name='var3')
    
    # Define a simple loss
    loss = var1**2 + var2**2 + var3**2
    
    # Create optimizer
    optimizer = tf.train.GradientDescentOptimizer(0.1)
    
    # Test with var_list as keyword argument
    grads_and_vars = optimizer.compute_gradients(loss, var_list=[var1, var2])
    assert len(grads_and_vars) == 2
    
    # Verify only specified variables have gradients
    variables_with_grads = [var for grad, var in grads_and_vars]
    assert var1 in variables_with_grads
    assert var2 in variables_with_grads
    assert var3 not in variables_with_grads
    
    # Test with positional argument (old way)
    grads_and_vars_pos = optimizer.compute_gradients(loss, [var1, var2])
    assert len(grads_and_vars_pos) == 2