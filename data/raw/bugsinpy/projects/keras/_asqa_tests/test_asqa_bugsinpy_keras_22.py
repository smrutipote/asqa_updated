import pytest
import numpy as np
from keras.engine.input_layer import InputLayer
from keras.layers import Dense, LSTM
from keras.models import Sequential
import tensorflow as tf


def test_input_layer_masking_propagation():
    """Test that InputLayer with supports_masking=True properly propagates masks"""
    # Create an InputLayer with masking support
    input_layer = InputLayer(input_shape=(10, 5), name='input')
    
    # Verify supports_masking is set to True
    assert input_layer.supports_masking == True
    
    # Create a model with masking-sensitive layer
    model = Sequential([
        input_layer,
        LSTM(32, return_sequences=True),
        Dense(1)
    ])
    
    # Create input data with padding (zeros that should be masked)
    batch_size = 2
    sequence_length = 10
    feature_dim = 5
    
    # First sequence: real data in first 7 timesteps, padding in last 3
    # Second sequence: real data in first 5 timesteps, padding in last 5
    x = np.random.random((batch_size, sequence_length, feature_dim))
    x[0, 7:, :] = 0  # Pad last 3 timesteps of first sequence
    x[1, 5:, :] = 0  # Pad last 5 timesteps of second sequence
    
    # Create explicit mask
    mask = np.ones((batch_size, sequence_length), dtype=bool)
    mask[0, 7:] = False  # Mask last 3 timesteps of first sequence
    mask[1, 5:] = False  # Mask last 5 timesteps of second sequence
    
    # Test that the model can handle masked input
    # This should not raise an error if masking is properly supported
    try:
        output = model(x, mask=mask)
        # The output should have the correct shape
        assert output.shape == (batch_size, sequence_length, 1)
    except Exception as e:
        pytest.fail(f"Model failed to handle masked input: {e}")


def test_input_layer_masking_with_embedding():
    """Test InputLayer masking with embedding layer that expects masking"""
    from keras.layers import Embedding
    
    # Create InputLayer for integer sequences
    input_layer = InputLayer(input_shape=(None,), dtype='int32', name='input')
    
    # Verify supports_masking is True
    assert input_layer.supports_masking == True
    
    # Create model with Embedding layer that uses masking
    model = Sequential([
        input_layer,
        Embedding(1000, 64, mask_zero=True),
        LSTM(32),
        Dense(1, activation='sigmoid')
    ])
    
    # Create padded sequences (0 should be masked)
    x = np.array([
        [1, 2, 3, 4, 5, 0, 0, 0],  # Sequence with padding
        [10, 20, 30, 0, 0, 0, 0, 0]  # Shorter sequence with more padding
    ])
    
    # This should work without errors if masking is properly supported
    try:
        output = model(x)
        assert output.shape == (2, 1)
    except Exception as e:
        pytest.fail(f"Model with masking failed: {e}")


def test_input_layer_masking_attribute_consistency():
    """Test that InputLayer masking attribute is consistent across different initialization methods"""
    # Test different ways of creating InputLayer
    layer1 = InputLayer(input_shape=(10,))
    layer2 = InputLayer(batch_input_shape=(None, 10))
    layer3 = InputLayer(input_shape=(None, 5))
    
    # All should have supports_masking = True due to the bug
    assert layer1.supports_masking == True
    assert layer2.supports_masking == True  
    assert layer3.supports_masking == True
    
    # Test that this affects mask propagation
    from keras.layers import Lambda
    
    # Create a layer that should receive masks
    def identity_fn(x, mask=None):
        if mask is not None:
            return x * tf.cast(tf.expand_dims(mask, -1), x.dtype)
        return x
    
    lambda_layer = Lambda(identity_fn, supports_masking=True)
    
    # Build a simple model
    model = Sequential([
        layer1,
        lambda_layer
    ])
    
    x = np.random.random((2, 10))
    mask = np.array([[True, True, False, False, True, True, True, False, False, False],
                     [True, True, True, True, True, False, False, False, False, False]])
    
    # This should work if masking is properly supported
    try:
        output = model(x, mask=mask)
        # Verify that masking was applied (masked positions should be zero)
        expected_output = x * mask.astype(float)
        np.testing.assert_array_almost_equal(output.numpy(), expected_output)
    except Exception as e:
        pytest.fail(f"Masking propagation failed: {e}")