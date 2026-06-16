import pytest
import numpy as np
from keras.models import Sequential
from keras.layers import Dense, Input
from keras import Model


def test_sequential_nested_model_batch_shape_access():
    """Test that Sequential model correctly handles batch_shape from nested models"""
    # Create an inner sequential model
    inner_model = Sequential([
        Input(shape=(10,), batch_size=32),
        Dense(5, activation='relu')
    ])
    
    # Create an outer sequential model containing the inner model
    outer_model = Sequential([
        inner_model,
        Dense(1, activation='sigmoid')
    ])
    
    # This should work - accessing batch_input_shape from the nested structure
    # The bug is that batch_shape and dtype variables are removed but still referenced
    try:
        # Force the model to build and access internal properties
        outer_model.build(input_shape=(None, 10))
        batch_shape = outer_model.layers[0].batch_input_shape
        assert batch_shape is not None
        assert batch_shape[0] == 32  # batch size should be preserved
        assert batch_shape[1] == 10  # input shape should be preserved
    except NameError as e:
        # This will catch the bug where batch_shape or dtype variables are referenced but not defined
        assert "batch_shape" in str(e) or "dtype" in str(e)
        pytest.fail(f"NameError due to undefined variable: {e}")


def test_sequential_deeply_nested_model_dtype_access():
    """Test dtype access in deeply nested Sequential models"""
    # Create a deeply nested structure
    level1 = Sequential([
        Input(shape=(5,), dtype='float32'),
        Dense(3)
    ])
    
    level2 = Sequential([level1, Dense(2)])
    level3 = Sequential([level2, Dense(1)])
    
    # This should expose the bug where dtype variable is referenced but not defined
    try:
        level3.build(input_shape=(None, 5))
        # Try to access properties that would trigger the buggy code path
        first_layer = level3.layers[0]
        while hasattr(first_layer, 'layers') and len(first_layer.layers) > 0:
            first_layer = first_layer.layers[0]
        
        dtype = first_layer.dtype
        assert dtype == 'float32'
    except NameError as e:
        assert "dtype" in str(e)
        pytest.fail(f"NameError due to undefined dtype variable: {e}")


def test_sequential_model_with_functional_api_nested():
    """Test Sequential containing a functional API model"""
    # Create a functional model
    inputs = Input(shape=(8,), batch_size=16)
    x = Dense(4, activation='relu')(inputs)
    functional_model = Model(inputs=inputs, outputs=x)
    
    # Wrap it in Sequential
    sequential_wrapper = Sequential([
        functional_model,
        Dense(2, activation='softmax')
    ])
    
    try:
        sequential_wrapper.build(input_shape=(None, 8))
        # Access the batch_input_shape which should trigger the buggy code
        batch_shape = sequential_wrapper.layers[0].batch_input_shape
        assert batch_shape[0] == 16
        assert batch_shape[1] == 8
    except NameError as e:
        if "batch_shape" in str(e):
            pytest.fail(f"batch_shape variable referenced but not defined: {e}")
        raise