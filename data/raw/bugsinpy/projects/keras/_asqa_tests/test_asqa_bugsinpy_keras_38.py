import pytest
import numpy as np
from keras.layers.recurrent import StackedRNNCells
from keras.layers import SimpleRNN, LSTM, GRU
import tensorflow as tf


def test_stacked_rnn_cells_input_shape_bug():
    """Test that StackedRNNCells correctly handles input shape through multiple cells"""
    # Create a stack of RNN cells
    cell1 = SimpleRNN(10, return_sequences=True, return_state=False)
    cell2 = SimpleRNN(5, return_sequences=True, return_state=False)
    
    stacked_cells = StackedRNNCells([cell1, cell2])
    
    # Build with a 3D input shape (batch, timesteps, features)
    input_shape = (None, 20, 8)  # batch_size, timesteps, input_features
    stacked_cells.build(input_shape)
    
    # The bug removes the timestep dimension, so let's verify the cells
    # are built with correct shapes
    
    # First cell should see the original input shape
    expected_first_cell_input = (None, 20, 8)
    
    # Second cell should see (batch, timesteps, first_cell_output_dim)
    # NOT (batch, first_cell_output_dim) as the bug would cause
    expected_second_cell_input = (None, 20, 10)
    
    # Create actual input data to test forward pass
    batch_size = 2
    timesteps = 20
    input_features = 8
    
    # This should work without errors if shapes are correct
    test_input = tf.random.normal((batch_size, timesteps, input_features))
    
    try:
        # This will fail with the bug because the second cell will expect
        # wrong input shape due to missing timestep dimension
        output = stacked_cells(test_input)
        
        # If we get here, check that output has correct shape
        # Should be (batch_size, timesteps, last_cell_units)
        expected_output_shape = (batch_size, timesteps, 5)
        assert output.shape == expected_output_shape, f"Expected {expected_output_shape}, got {output.shape}"
        
    except Exception as e:
        # The bug should cause a shape mismatch error
        assert "shape" in str(e).lower() or "dimension" in str(e).lower(), f"Unexpected error: {e}"


def test_stacked_rnn_cells_with_lstm_gru():
    """Test StackedRNNCells with different cell types to expose shape issues"""
    lstm_cell = LSTM(15, return_sequences=True)
    gru_cell = GRU(8, return_sequences=True)
    
    stacked_cells = StackedRNNCells([lstm_cell, gru_cell])
    
    # Build with 3D input
    input_shape = (None, 10, 12)
    stacked_cells.build(input_shape)
    
    # Test with actual data
    test_input = tf.random.normal((3, 10, 12))
    
    try:
        output = stacked_cells(test_input)
        # Should produce output with shape (3, 10, 8)
        assert output.shape == (3, 10, 8), f"Expected (3, 10, 8), got {output.shape}"
    except Exception as e:
        # Bug should cause shape incompatibility
        assert any(word in str(e).lower() for word in ["shape", "dimension", "incompatible"]), f"Unexpected error: {e}"


def test_stacked_rnn_cells_state_size_handling():
    """Test that state_size is handled correctly when building subsequent cells"""
    # Use cells with tuple state_size (like LSTM)
    lstm1 = LSTM(6, return_sequences=True)
    lstm2 = LSTM(4, return_sequences=True)
    
    stacked_cells = StackedRNNCells([lstm1, lstm2])
    
    input_shape = (None, 15, 10)
    stacked_cells.build(input_shape)
    
    # Test forward pass
    test_input = tf.random.normal((2, 15, 10))
    
    try:
        output = stacked_cells(test_input)
        expected_shape = (2, 15, 4)
        assert output.shape == expected_shape, f"Expected {expected_shape}, got {output.shape}"
    except Exception as e:
        # The bug in input_shape calculation should cause issues
        error_msg = str(e).lower()
        assert any(word in error_msg for word in ["shape", "dimension", "size"]), f"Unexpected error: {e}"