import pytest
import numpy as np
import warnings
from keras.layers.recurrent import StackedRNNCells, SimpleRNNCell, LSTMCell, GRUCell, RNN
from keras.models import Sequential
from keras.layers import Dense
import keras.backend as K


def test_stacked_rnn_cells_state_order_default():
    """Test that StackedRNNCells returns states in natural order by default"""
    cell1 = SimpleRNNCell(10)
    cell2 = SimpleRNNCell(20)
    stacked_cell = StackedRNNCells([cell1, cell2])
    
    # State size should be [10, 20] in natural order
    expected_state_size = (10, 20)
    assert stacked_cell.state_size == expected_state_size
    
    # Test with actual computation
    inputs = np.random.random((1, 5))
    states = [np.random.random((1, 10)), np.random.random((1, 20))]
    
    output, new_states = stacked_cell.call(inputs, states)
    
    # First state should correspond to first cell (10 units)
    assert new_states[0].shape[-1] == 10
    # Second state should correspond to second cell (20 units)  
    assert new_states[1].shape[-1] == 20


def test_stacked_rnn_cells_reverse_state_order():
    """Test that StackedRNNCells with reverse_state_order=True maintains old behavior"""
    cell1 = SimpleRNNCell(10)
    cell2 = SimpleRNNCell(20)
    
    with warnings.catch_warnings(record=True) as w:
        stacked_cell = StackedRNNCells([cell1, cell2], reverse_state_order=True)
        assert len(w) == 1
        assert "reverse_state_order=True" in str(w[0].message)
    
    # State size should be [20, 10] in reverse order
    expected_state_size = (20, 10)
    assert stacked_cell.state_size == expected_state_size


def test_stacked_lstm_cells_state_order():
    """Test StackedRNNCells with LSTM cells which have multiple states per cell"""
    cell1 = LSTMCell(10)  # state_size = (10, 10) for [h, c]
    cell2 = LSTMCell(20)  # state_size = (20, 20) for [h, c]
    stacked_cell = StackedRNNCells([cell1, cell2])
    
    # Natural order should be [h1, c1, h2, c2] = [10, 10, 20, 20]
    expected_state_size = (10, 10, 20, 20)
    assert stacked_cell.state_size == expected_state_size
    
    # Test with reverse order
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stacked_cell_reverse = StackedRNNCells([cell1, cell2], reverse_state_order=True)
    
    # Reverse order should be [h2, c2, h1, c1] = [20, 20, 10, 10]
    expected_reverse_state_size = (20, 20, 10, 10)
    assert stacked_cell_reverse.state_size == expected_reverse_state_size


def test_stacked_rnn_cells_output_size():
    """Test that StackedRNNCells correctly reports output_size from last cell"""
    cell1 = SimpleRNNCell(10)
    cell2 = SimpleRNNCell(20)
    stacked_cell = StackedRNNCells([cell1, cell2])
    
    # Output size should match the last cell's output size
    assert stacked_cell.output_size == 20


def test_rnn_layer_with_stacked_cells_return_state():
    """Test RNN layer with StackedRNNCells when return_state=True"""
    cell1 = SimpleRNNCell(10)
    cell2 = SimpleRNNCell(20)
    stacked_cell = StackedRNNCells([cell1, cell2])
    
    rnn_layer = RNN(stacked_cell, return_state=True)
    
    # Build the layer
    input_shape = (None, 5, 30)  # batch, timesteps, features
    rnn_layer.build(input_shape)
    
    # Test computation shape
    inputs = np.random.random((2, 5, 30))
    results = rnn_layer(inputs)
    
    # Should return [output, state1, state2]
    assert len(results) == 3
    output, state1, state2 = results
    
    # Output should have shape of last cell
    assert output.shape[-1] == 20
    # States should be in natural order: first cell (10), second cell (20)
    assert state1.shape[-1] == 10
    assert state2.shape[-1] == 20


def test_cell_output_size_attribute():
    """Test that RNN cells have output_size attribute"""
    simple_cell = SimpleRNNCell(15)
    assert hasattr(simple_cell, 'output_size')
    assert simple_cell.output_size == 15
    
    gru_cell = GRUCell(25)
    assert hasattr(gru_cell, 'output_size')
    assert gru_cell.output_size == 25
    
    lstm_cell = LSTMCell(35)
    assert hasattr(lstm_cell, 'output_size')
    assert lstm_cell.output_size == 35


def test_rnn_compute_output_shape_with_output_size():
    """Test that RNN layer uses output_size for shape computation"""
    # Create a custom cell that has different output_size and state_size[0]
    class CustomCell:
        def __init__(self):
            self.state_size = (50, 30)  # First element is 50
            self.output_size = 40       # But output size is 40
            
        def build(self, input_shape):
            pass
            
        def call(self, inputs, states):
            return inputs, states
    
    custom_cell = CustomCell()
    rnn_layer = RNN(custom_cell)
    
    input_shape = (None, 10, 20)
    output_shape = rnn_layer.compute_output_shape(input_shape)
    
    # Should use output_size (40) not state_size[0] (50)
    assert output_shape[-1] == 40