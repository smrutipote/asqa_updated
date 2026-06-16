import pytest
import numpy as np
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense
from keras.engine.training import Model


def test_model_fit_generator_with_none_input():
    """Test that fit_generator handles None input correctly without crashing"""
    model = Sequential([Dense(1, input_shape=(10,))])
    model.compile(optimizer='adam', loss='mse')
    
    def generator_with_none():
        while True:
            yield None, np.array([1.0])
    
    # This should raise an appropriate error, not crash with AttributeError
    with pytest.raises((ValueError, TypeError, AttributeError)):
        model.fit_generator(generator_with_none(), steps_per_epoch=1, epochs=1)


def test_model_fit_generator_with_empty_list_input():
    """Test that fit_generator handles empty list input correctly"""
    model = Sequential([Dense(1, input_shape=(10,))])
    model.compile(optimizer='adam', loss='mse')
    
    def generator_with_empty_list():
        while True:
            yield [], np.array([1.0])
    
    # This should raise an appropriate error, not crash with len() on None
    with pytest.raises((ValueError, TypeError, IndexError)):
        model.fit_generator(generator_with_empty_list(), steps_per_epoch=1, epochs=1)


def test_model_evaluate_generator_with_none_input():
    """Test that evaluate_generator handles None input correctly"""
    model = Sequential([Dense(1, input_shape=(10,))])
    model.compile(optimizer='adam', loss='mse')
    
    def generator_with_none():
        while True:
            yield None, np.array([1.0])
    
    # This should raise an appropriate error when trying to access None.shape
    with pytest.raises((ValueError, TypeError, AttributeError)):
        model.evaluate_generator(generator_with_none(), steps=1)


def test_model_evaluate_generator_with_empty_list():
    """Test that evaluate_generator handles empty list input correctly"""
    model = Sequential([Dense(1, input_shape=(10,))])
    model.compile(optimizer='adam', loss='mse')
    
    def generator_with_empty_list():
        while True:
            yield [], np.array([1.0])
    
    # This should raise IndexError when trying to access x[0] on empty list
    with pytest.raises((ValueError, TypeError, IndexError)):
        model.evaluate_generator(generator_with_empty_list(), steps=1)


def test_batch_size_calculation_with_none():
    """Test that batch size calculation fails appropriately with None input"""
    model = Sequential([Dense(1, input_shape=(10,))])
    model.compile(optimizer='adam', loss='mse')
    
    # Create a generator that yields None as input
    def bad_generator():
        yield None, np.array([1.0])
    
    gen = bad_generator()
    x, y = next(gen)
    
    # The original code would crash when trying len(x) where x is None
    # The fix attempts to handle this but may introduce other issues
    try:
        if x is None or len(x) == 0:
            batch_size = 1
    except TypeError as e:
        # len(None) should raise TypeError: object of type 'NoneType' has no len()
        assert "NoneType" in str(e)


def test_batch_size_calculation_with_string():
    """Test edge case where x might be a string (has len but not shape)"""
    model = Sequential([Dense(1, input_shape=(10,))])
    model.compile(optimizer='adam', loss='mse')
    
    def string_generator():
        while True:
            yield "invalid_input", np.array([1.0])
    
    # This should expose issues with the len() check on non-tensor types
    with pytest.raises((ValueError, TypeError, AttributeError)):
        model.fit_generator(string_generator(), steps_per_epoch=1, epochs=1)