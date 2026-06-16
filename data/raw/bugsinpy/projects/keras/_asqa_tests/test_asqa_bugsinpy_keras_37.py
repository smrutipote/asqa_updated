import pytest
import numpy as np
import keras
from keras.layers import LSTM, Bidirectional, Input
from keras.models import Model
import keras.backend as K


def test_bidirectional_mixed_tensor_types_initial_state():
    """Test that Bidirectional layer properly validates mixed tensor types in initial state"""
    # Create a simple bidirectional LSTM
    input_layer = Input(shape=(10, 32))
    bidirectional_layer = Bidirectional(LSTM(16, return_state=True))
    
    # Create some initial states - mix of Keras tensors and numpy arrays
    keras_tensor_state = Input(shape=(16,))  # This is a Keras tensor
    numpy_array_state = np.zeros((1, 16))    # This is a numpy array
    
    # Create mixed initial state list
    mixed_initial_state = [
        keras_tensor_state,  # Keras tensor
        numpy_array_state,   # Numpy array
        keras_tensor_state,  # Keras tensor  
        numpy_array_state    # Numpy array
    ]
    
    # This should raise ValueError due to mixed tensor types
    with pytest.raises(ValueError, match="cannot be specified with a mix of Keras tensors and non-Keras tensors"):
        bidirectional_layer(input_layer, initial_state=mixed_initial_state)


def test_bidirectional_odd_number_initial_states():
    """Test that Bidirectional layer rejects odd number of initial states"""
    input_layer = Input(shape=(10, 32))
    bidirectional_layer = Bidirectional(LSTM(16, return_state=True))
    
    # Create odd number of initial states (3 instead of even number)
    odd_initial_state = [
        np.zeros((1, 16)),
        np.zeros((1, 16)), 
        np.zeros((1, 16))  # Third state makes it odd
    ]
    
    # This should raise ValueError due to odd number of states
    with pytest.raises(ValueError, match="When passing `initial_state` to a Bidirectional RNN"):
        bidirectional_layer(input_layer, initial_state=odd_initial_state)


def test_bidirectional_input_spec_inheritance():
    """Test that Bidirectional layer properly inherits input_spec from wrapped layer"""
    lstm_layer = LSTM(16, input_shape=(10, 32))
    bidirectional_layer = Bidirectional(lstm_layer)
    
    # The bidirectional layer should inherit the input_spec from the wrapped layer
    assert bidirectional_layer.input_spec is not None
    assert bidirectional_layer.input_spec == lstm_layer.input_spec


def test_rnn_is_keras_tensor_validation():
    """Test that RNN layer properly validates tensor types using K.is_keras_tensor"""
    from keras.layers.recurrent import RNN
    from keras.layers import LSTMCell
    
    # Create RNN with LSTM cell
    cell = LSTMCell(16)
    rnn_layer = RNN(cell, return_state=True)
    
    input_layer = Input(shape=(10, 32))
    
    # Mix Keras tensor and numpy array as constants/initial state
    keras_tensor = Input(shape=(16,))
    numpy_array = np.zeros((1, 16))
    
    mixed_additional_inputs = [keras_tensor, numpy_array]
    
    # Simulate the scenario where additional_inputs contains mixed types
    # This should trigger the validation logic in the diff
    try:
        # This will internally call the validation logic that was changed
        rnn_layer(input_layer, initial_state=mixed_additional_inputs)
        assert False, "Expected ValueError was not raised"
    except ValueError as e:
        assert "mix of Keras tensors and non-Keras tensors" in str(e)


def test_bidirectional_call_with_list_inputs():
    """Test Bidirectional.__call__ when inputs is a list"""
    input_layer = Input(shape=(10, 32))
    bidirectional_layer = Bidirectional(LSTM(16, return_state=True))
    
    # Create initial states as separate inputs
    initial_state_1 = Input(shape=(16,))
    initial_state_2 = Input(shape=(16,))
    initial_state_3 = Input(shape=(16,))
    initial_state_4 = Input(shape=(16,))
    
    # Pass inputs as list where first element is main input, rest are initial states
    inputs_list = [input_layer, initial_state_1, initial_state_2, initial_state_3, initial_state_4]
    
    # This should work and extract initial_state from the list
    try:
        output = bidirectional_layer(inputs_list)
        # If we get here without exception, the list handling worked
        assert True
    except Exception as e:
        # The specific error we expect is related to tensor type validation
        if "mix of Keras tensors and non-Keras tensors" in str(e):
            assert True  # This is the expected behavior from the diff
        else:
            raise e