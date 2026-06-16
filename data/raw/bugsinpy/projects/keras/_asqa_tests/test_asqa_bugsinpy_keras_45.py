import pytest
import numpy as np
import tensorflow as tf
from keras.layers.recurrent import LSTMCell
from keras import backend as K


def test_lstm_cell_bias_handling_with_use_bias_false():
    """Test that LSTMCell respects use_bias=False parameter"""
    # Create LSTM cell with use_bias=False
    cell = LSTMCell(units=4, use_bias=False)
    
    # Build the cell with input shape
    cell.build(input_shape=(None, 3))
    
    # Verify bias attributes are None when use_bias=False
    assert cell.bias_i is None
    assert cell.bias_f is None
    assert cell.bias_c is None
    assert cell.bias_o is None
    
    # Create test inputs
    batch_size = 2
    input_dim = 3
    units = 4
    
    inputs = tf.constant(np.random.random((batch_size, input_dim)), dtype=tf.float32)
    states = [
        tf.constant(np.random.random((batch_size, units)), dtype=tf.float32),
        tf.constant(np.random.random((batch_size, units)), dtype=tf.float32)
    ]
    
    # This should not raise an error even though bias attributes are None
    output, new_states = cell.call(inputs, states)
    
    # Verify output shape
    assert output.shape == (batch_size, units)
    assert len(new_states) == 2
    assert new_states[0].shape == (batch_size, units)
    assert new_states[1].shape == (batch_size, units)


def test_lstm_cell_bias_handling_with_use_bias_true():
    """Test that LSTMCell properly uses bias when use_bias=True"""
    # Create LSTM cell with use_bias=True (default)
    cell = LSTMCell(units=4, use_bias=True)
    
    # Build the cell with input shape
    cell.build(input_shape=(None, 3))
    
    # Verify bias attributes exist when use_bias=True
    assert cell.bias_i is not None
    assert cell.bias_f is not None
    assert cell.bias_c is not None
    assert cell.bias_o is not None
    
    # Create test inputs
    batch_size = 2
    input_dim = 3
    units = 4
    
    inputs = tf.constant(np.random.random((batch_size, input_dim)), dtype=tf.float32)
    states = [
        tf.constant(np.random.random((batch_size, units)), dtype=tf.float32),
        tf.constant(np.random.random((batch_size, units)), dtype=tf.float32)
    ]
    
    # This should work normally
    output, new_states = cell.call(inputs, states)
    
    # Verify output shape
    assert output.shape == (batch_size, units)
    assert len(new_states) == 2
    assert new_states[0].shape == (batch_size, units)
    assert new_states[1].shape == (batch_size, units)


def test_lstm_cell_output_difference_with_and_without_bias():
    """Test that outputs differ when bias is used vs not used"""
    units = 4
    input_dim = 3
    batch_size = 2
    
    # Create identical inputs
    inputs = tf.constant(np.random.random((batch_size, input_dim)), dtype=tf.float32)
    states = [
        tf.constant(np.random.random((batch_size, units)), dtype=tf.float32),
        tf.constant(np.random.random((batch_size, units)), dtype=tf.float32)
    ]
    
    # Create cell with bias
    cell_with_bias = LSTMCell(units=units, use_bias=True)
    cell_with_bias.build(input_shape=(None, input_dim))
    
    # Create cell without bias
    cell_without_bias = LSTMCell(units=units, use_bias=False)
    cell_without_bias.build(input_shape=(None, input_dim))
    
    # Copy kernel weights to make them identical
    cell_without_bias.kernel_i.assign(cell_with_bias.kernel_i)
    cell_without_bias.kernel_f.assign(cell_with_bias.kernel_f)
    cell_without_bias.kernel_c.assign(cell_with_bias.kernel_c)
    cell_without_bias.kernel_o.assign(cell_with_bias.kernel_o)
    cell_without_bias.recurrent_kernel_i.assign(cell_with_bias.recurrent_kernel_i)
    cell_without_bias.recurrent_kernel_f.assign(cell_with_bias.recurrent_kernel_f)
    cell_without_bias.recurrent_kernel_c.assign(cell_with_bias.recurrent_kernel_c)
    cell_without_bias.recurrent_kernel_o.assign(cell_with_bias.recurrent_kernel_o)
    
    # Get outputs
    output_with_bias, _ = cell_with_bias.call(inputs, states)
    output_without_bias, _ = cell_without_bias.call(inputs, states)
    
    # Outputs should be different when bias is present vs absent
    assert not np.allclose(output_with_bias.numpy(), output_without_bias.numpy(), rtol=1e-5)