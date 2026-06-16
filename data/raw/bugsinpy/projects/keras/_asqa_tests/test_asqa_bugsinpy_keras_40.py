import pytest
import numpy as np
from keras.layers import RNN, SimpleRNNCell, LSTMCell, GRUCell
from keras.models import Sequential
import tensorflow as tf


def test_rnn_compute_output_shape_with_different_state_sizes():
    """Test RNN compute_output_shape with cells having different state sizes"""
    
    # Test with LSTM cell which has state_size = [units, units]
    lstm_cell = LSTMCell(64)
    rnn_lstm = RNN(lstm_cell, return_state=True, return_sequences=False)
    
    input_shape = (None, 10, 32)  # (batch, timesteps, features)
    output_shapes = rnn_lstm.compute_output_shape(input_shape)
    
    # LSTM has two states (hidden and cell), both with size 64
    # Before the fix: state_shape would incorrectly use output_dim (64) for both states
    # After the fix: state_shape should use actual state dimensions
    expected_main_output = (None, 64)
    expected_hidden_state = (None, 64)
    expected_cell_state = (None, 64)
    
    assert len(output_shapes) == 3, f"Expected 3 outputs, got {len(output_shapes)}"
    assert output_shapes[0] == expected_main_output
    assert output_shapes[1] == expected_hidden_state
    assert output_shapes[2] == expected_cell_state


def test_rnn_compute_output_shape_with_custom_cell_different_state_sizes():
    """Test with a custom cell that has different state sizes"""
    
    class CustomCell(tf.keras.layers.Layer):
        def __init__(self, units1, units2, **kwargs):
            super().__init__(**kwargs)
            self.units1 = units1
            self.units2 = units2
            self.state_size = [units1, units2]  # Two states with different sizes
            self.output_size = units1
            
        def call(self, inputs, states):
            # Dummy implementation
            return inputs[:, :self.units1], states
            
        def get_initial_state(self, inputs=None, batch_size=None, dtype=None):
            return [tf.zeros((batch_size, self.units1)), 
                   tf.zeros((batch_size, self.units2))]
    
    # Create custom cell with different state sizes
    custom_cell = CustomCell(32, 64)  # First state: 32, second state: 64
    rnn_custom = RNN(custom_cell, return_state=True, return_sequences=False)
    
    input_shape = (None, 10, 16)
    output_shapes = rnn_custom.compute_output_shape(input_shape)
    
    # The bug would cause both states to have size 32 (output_dim)
    # The fix should give correct sizes: 32 and 64
    expected_main_output = (None, 32)
    expected_state1 = (None, 32)
    expected_state2 = (None, 64)  # This would be wrong before the fix
    
    assert len(output_shapes) == 3
    assert output_shapes[0] == expected_main_output
    assert output_shapes[1] == expected_state1
    assert output_shapes[2] == expected_state2


def test_rnn_compute_output_shape_single_state_size():
    """Test that single state size still works correctly"""
    
    simple_cell = SimpleRNNCell(50)
    rnn_simple = RNN(simple_cell, return_state=True, return_sequences=False)
    
    input_shape = (None, 8, 20)
    output_shapes = rnn_simple.compute_output_shape(input_shape)
    
    expected_main_output = (None, 50)
    expected_state = (None, 50)
    
    assert len(output_shapes) == 2
    assert output_shapes[0] == expected_main_output
    assert output_shapes[1] == expected_state


def test_rnn_compute_output_shape_return_sequences_with_states():
    """Test with return_sequences=True and return_state=True"""
    
    class MultiStateCell(tf.keras.layers.Layer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.state_size = [16, 32, 8]  # Three states with different sizes
            self.output_size = 16
            
        def call(self, inputs, states):
            return inputs[:, :16], states
            
        def get_initial_state(self, inputs=None, batch_size=None, dtype=None):
            return [tf.zeros((batch_size, 16)), 
                   tf.zeros((batch_size, 32)),
                   tf.zeros((batch_size, 8))]
    
    multi_cell = MultiStateCell()
    rnn_multi = RNN(multi_cell, return_state=True, return_sequences=True)
    
    input_shape = (None, 5, 24)
    output_shapes = rnn_multi.compute_output_shape(input_shape)
    
    expected_main_output = (None, 5, 16)  # sequences returned
    expected_state1 = (None, 16)
    expected_state2 = (None, 32)
    expected_state3 = (None, 8)
    
    assert len(output_shapes) == 4
    assert output_shapes[0] == expected_main_output
    assert output_shapes[1] == expected_state1
    assert output_shapes[2] == expected_state2
    assert output_shapes[3] == expected_state3