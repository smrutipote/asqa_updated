import pytest
import tensorflow as tf
import numpy as np
from keras.backend.tensorflow_backend import Function
from keras import backend as K


def test_function_session_kwargs_modification():
    """Test that session_kwargs are not modified when creating a Function."""
    # Create a simple computation graph
    x = tf.placeholder(tf.float32, shape=(None, 2))
    y = tf.placeholder(tf.float32, shape=(None, 1))
    z = tf.matmul(x, tf.constant([[1.0], [2.0]]))
    
    # Create session_kwargs with options and run_metadata
    original_session_kwargs = {
        'options': tf.RunOptions(trace_level=tf.RunOptions.FULL_TRACE),
        'run_metadata': tf.RunMetadata(),
        'other_key': 'some_value'
    }
    
    # Store original keys to verify they aren't modified
    original_keys = set(original_session_kwargs.keys())
    
    # Create Function - this should not modify the original session_kwargs
    try:
        func = Function([x], [z], session_kwargs=original_session_kwargs)
    except ValueError:
        # Expected to fail due to unsupported keys, but session_kwargs should not be modified
        pass
    
    # Verify that original session_kwargs dictionary was not modified
    assert set(original_session_kwargs.keys()) == original_keys
    assert 'options' in original_session_kwargs
    assert 'run_metadata' in original_session_kwargs
    assert 'other_key' in original_session_kwargs


def test_function_run_metadata_with_old_tensorflow():
    """Test that run_metadata handling works correctly with different TF versions."""
    # Create a simple computation
    x = tf.placeholder(tf.float32, shape=(None, 2))
    z = tf.reduce_sum(x, axis=1, keepdims=True)
    
    # Create session_kwargs with run_metadata
    session_kwargs = {
        'run_metadata': tf.RunMetadata()
    }
    
    # Create Function
    func = Function([x], [z], session_kwargs=session_kwargs)
    
    # Test input
    test_input = np.array([[1.0, 2.0], [3.0, 4.0]])
    
    # This should work regardless of TF version when using numpy inputs
    result = func([test_input])
    
    # Verify result shape and values
    assert len(result) == 1
    assert result[0].shape == (2, 1)
    np.testing.assert_array_almost_equal(result[0], [[3.0], [7.0]])


def test_function_callable_with_run_options():
    """Test that run_options are properly handled in callable creation."""
    # Create a simple computation
    x = tf.placeholder(tf.float32, shape=(2,))
    y = x * 2
    
    # Create session_kwargs with options
    session_kwargs = {
        'options': tf.RunOptions(trace_level=tf.RunOptions.FULL_TRACE)
    }
    
    # Create Function
    func = Function([x], [y], session_kwargs=session_kwargs)
    
    # Verify that run_options was extracted
    assert func.run_options is not None
    assert func.run_options.trace_level == tf.RunOptions.FULL_TRACE
    
    # Test execution
    test_input = np.array([1.0, 2.0])
    result = func([test_input])
    
    assert len(result) == 1
    np.testing.assert_array_almost_equal(result[0], [2.0, 4.0])


def test_function_empty_session_kwargs():
    """Test Function creation with empty session_kwargs."""
    x = tf.placeholder(tf.float32, shape=(2,))
    y = x + 1
    
    # Empty session_kwargs should work
    func = Function([x], [y], session_kwargs={})
    
    assert func.run_options is None
    assert func.run_metadata is None
    
    # Test execution
    test_input = np.array([1.0, 2.0])
    result = func([test_input])
    
    assert len(result) == 1
    np.testing.assert_array_almost_equal(result[0], [2.0, 3.0])