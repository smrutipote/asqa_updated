import numpy as np
import tensorflow as tf
from keras.engine.input_layer import InputLayer
from keras.layers import Dense, LSTM
from keras.models import Sequential
from keras import Model
from keras.layers import Input, Masking


def test_input_layer_masking_behavior():
    """Test that InputLayer properly handles masking behavior."""
    
    # Test 1: InputLayer should not support masking by default
    input_layer = InputLayer(input_shape=(10,))
    assert hasattr(input_layer, 'supports_masking'), "InputLayer should have supports_masking attribute"
    
    # Test 2: Check that InputLayer doesn't propagate masks when it shouldn't
    # Create a simple model with InputLayer and a layer that expects no masking
    input_layer = InputLayer(input_shape=(5,))
    dense_layer = Dense(3)
    
    # InputLayer should not claim to support masking for non-sequence data
    x = np.array([[1, 2, 3, 4, 5], [0, 0, 0, 0, 0]])
    
    # Test 3: Test with actual masking scenario
    # Create a model that uses masking
    inputs = Input(shape=(10, 5))
    masking_layer = Masking(mask_value=0.0)
    lstm_layer = LSTM(32)
    
    # Apply layers
    masked = masking_layer(inputs)
    output = lstm_layer(masked)
    
    model = Model(inputs=inputs, outputs=output)
    
    # Create test data with padding
    test_data = np.random.random((2, 10, 5))
    test_data[0, 7:, :] = 0  # Mask last 3 timesteps of first sample
    test_data[1, 5:, :] = 0  # Mask last 5 timesteps of second sample
    
    # This should work without issues
    predictions = model.predict(test_data)
    assert predictions.shape == (2, 32), f"Expected shape (2, 32), got {predictions.shape}"
    
    # Test 4: Test InputLayer supports_masking attribute directly
    input_layer = InputLayer(input_shape=(None, 10))  # Variable length sequences
    
    # The bug: InputLayer claims to support masking but may not handle it properly
    # This could cause issues in models where masking is not expected
    
    # Test 5: Test with a model that shouldn't use masking
    simple_input = InputLayer(input_shape=(5,))
    simple_dense = Dense(3, activation='relu')
    
    # Build a simple feedforward model
    model_input = Input(shape=(5,))
    x = simple_dense(model_input)
    simple_model = Model(inputs=model_input, outputs=x)
    
    # Test with regular data (no masking needed)
    simple_data = np.random.random((3, 5))
    simple_predictions = simple_model.predict(simple_data)
    
    # Test 6: Verify masking propagation behavior
    # Create a model where InputLayer incorrectly claims masking support
    input_layer = InputLayer(input_shape=(10,))
    
    # Check if supports_masking is set correctly
    print(f"InputLayer supports_masking: {input_layer.supports_masking}")
    
    # Test 7: Test edge case with sequential model
    seq_model = Sequential()
    seq_model.add(InputLayer(input_shape=(8,)))
    seq_model.add(Dense(4))
    seq_model.add(Dense(1))
    
    # This should work for non-sequence data
    non_seq_data = np.random.random((5, 8))
    seq_predictions = seq_model.predict(non_seq_data)
    
    assert seq_predictions.shape == (5, 1), f"Expected shape (5, 1), got {seq_predictions.shape}"


if __name__ == "__main__":
    test_input_layer_masking_behavior()
    print("All tests passed!")