import pytest
import numpy as np
from keras.models import Sequential, Model
from keras.layers import Dense, Input
from keras import layers

def test_sequential_nested_model_batch_shape_dtype():
    """Test that Sequential model correctly handles batch_shape and dtype from nested models."""
    
    # Create a nested model structure
    inner_input = Input(shape=(10,), batch_size=32, dtype='float32')
    inner_dense = Dense(5)(inner_input)
    inner_model = Model(inputs=inner_input, outputs=inner_dense)
    
    # Create another nested model
    middle_input = Input(shape=(10,), batch_size=32, dtype='float32')
    middle_layer = inner_model(middle_input)
    middle_model = Model(inputs=middle_input, outputs=middle_layer)
    
    # Create Sequential model with nested model as first layer
    seq_model = Sequential()
    seq_model.add(middle_model)
    seq_model.add(Dense(3))
    
    # Test that batch_shape is correctly extracted
    assert hasattr(seq_model, 'batch_input_shape'), "Sequential model should have batch_input_shape"
    expected_batch_shape = (32, 10)
    assert seq_model.batch_input_shape == expected_batch_shape, f"Expected {expected_batch_shape}, got {seq_model.batch_input_shape}"
    
    # Test that dtype is correctly extracted
    assert hasattr(seq_model, 'dtype'), "Sequential model should have dtype"
    expected_dtype = 'float32'
    assert seq_model.dtype == expected_dtype, f"Expected {expected_dtype}, got {seq_model.dtype}"

def test_sequential_deeply_nested_model():
    """Test Sequential with deeply nested models (3+ levels)."""
    
    # Level 1: Base model
    base_input = Input(shape=(5,), batch_size=16, dtype='float64')
    base_output = Dense(4)(base_input)
    base_model = Model(inputs=base_input, outputs=base_output)
    
    # Level 2: Middle model
    middle_input = Input(shape=(5,), batch_size=16, dtype='float64')
    middle_output = base_model(middle_input)
    middle_model = Model(inputs=middle_input, outputs=middle_output)
    
    # Level 3: Outer model
    outer_input = Input(shape=(5,), batch_size=16, dtype='float64')
    outer_output = middle_model(outer_input)
    outer_model = Model(inputs=outer_input, outputs=outer_output)
    
    # Sequential with deeply nested model
    seq_model = Sequential([outer_model, Dense(2)])
    
    # Verify properties are correctly extracted from the deepest level
    assert seq_model.batch_input_shape == (16, 5)
    assert seq_model.dtype == 'float64'

def test_sequential_mixed_layer_types():
    """Test Sequential with mix of regular layers and nested models."""
    
    # Create a nested model
    nested_input = Input(shape=(8,), batch_size=64, dtype='float16')
    nested_output = Dense(6)(nested_input)
    nested_model = Model(inputs=nested_input, outputs=nested_output)
    
    # Sequential starting with nested model
    seq_model = Sequential()
    seq_model.add(nested_model)
    seq_model.add(Dense(4, activation='relu'))
    seq_model.add(Dense(2, activation='softmax'))
    
    # Properties should come from the nested model
    assert seq_model.batch_input_shape == (64, 8)
    assert seq_model.dtype == 'float16'

def test_sequential_no_nested_model():
    """Test Sequential with regular layers only (control test)."""
    
    seq_model = Sequential()
    seq_model.add(Dense(10, input_shape=(5,), batch_size=8, dtype='float32'))
    seq_model.add(Dense(3))
    
    # Should work normally with regular layers
    assert seq_model.batch_input_shape == (8, 5)
    assert seq_model.dtype == 'float32'

if __name__ == '__main__':
    test_sequential_nested_model_batch_shape_dtype()
    test_sequential_deeply_nested_model()
    test_sequential_mixed_layer_types()
    test_sequential_no_nested_model()
    print("All tests passed!")