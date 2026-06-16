import pytest
import numpy as np
import keras.backend as K
from keras.initializers import RandomNormal, RandomUniform, TruncatedNormal, VarianceScaling, Orthogonal


def test_random_normal_seed_increment():
    """Test that RandomNormal initializer increments seed properly"""
    initializer = RandomNormal(seed=42)
    
    # First call
    x1 = initializer((10, 10))
    # Second call - should use incremented seed
    x2 = initializer((10, 10))
    
    # Evaluate tensors
    val1 = K.eval(x1)
    val2 = K.eval(x2)
    
    # Values should be different due to seed increment
    assert not np.allclose(val1, val2), "RandomNormal should produce different values with seed increment"


def test_random_uniform_seed_increment():
    """Test that RandomUniform initializer increments seed properly"""
    initializer = RandomUniform(seed=42)
    
    # First call
    x1 = initializer((10, 10))
    # Second call - should use incremented seed
    x2 = initializer((10, 10))
    
    # Evaluate tensors
    val1 = K.eval(x1)
    val2 = K.eval(x2)
    
    # Values should be different due to seed increment
    assert not np.allclose(val1, val2), "RandomUniform should produce different values with seed increment"


def test_truncated_normal_seed_increment():
    """Test that TruncatedNormal initializer increments seed properly"""
    initializer = TruncatedNormal(seed=42)
    
    # First call
    x1 = initializer((10, 10))
    # Second call - should use incremented seed
    x2 = initializer((10, 10))
    
    # Evaluate tensors
    val1 = K.eval(x1)
    val2 = K.eval(x2)
    
    # Values should be different due to seed increment
    assert not np.allclose(val1, val2), "TruncatedNormal should produce different values with seed increment"


def test_variance_scaling_seed_increment():
    """Test that VarianceScaling initializer increments seed properly"""
    initializer = VarianceScaling(seed=42)
    
    # First call
    x1 = initializer((10, 10))
    # Second call - should use incremented seed
    x2 = initializer((10, 10))
    
    # Evaluate tensors
    val1 = K.eval(x1)
    val2 = K.eval(x2)
    
    # Values should be different due to seed increment
    assert not np.allclose(val1, val2), "VarianceScaling should produce different values with seed increment"


def test_orthogonal_seed_increment():
    """Test that Orthogonal initializer increments seed properly"""
    initializer = Orthogonal(seed=42)
    
    # First call
    x1 = initializer((10, 10))
    # Second call - should use incremented seed
    x2 = initializer((10, 10))
    
    # Evaluate tensors
    val1 = K.eval(x1)
    val2 = K.eval(x2)
    
    # Values should be different due to seed increment
    assert not np.allclose(val1, val2), "Orthogonal should produce different values with seed increment"


@pytest.mark.skipif(K.backend() == 'theano', reason='theano returns tuples for update ops')
def test_update_returns_tensor():
    """Test that update operations return tensors, not ops"""
    x = K.variable(np.ones((3, 4)))
    new_x = np.random.random((3, 4))
    
    result = K.update(x, new_x)
    
    # Should be able to evaluate the result directly
    evaluated = K.eval(result)
    assert np.allclose(evaluated, new_x), "update should return the updated tensor value"


@pytest.mark.skipif(K.backend() == 'theano', reason='theano returns tuples for update ops')
def test_update_add_returns_tensor():
    """Test that update_add operations return tensors, not ops"""
    x = K.variable(np.ones((3, 4)))
    increment = np.random.random((3, 4))
    
    result = K.update_add(x, increment)
    
    # Should be able to evaluate the result directly
    evaluated = K.eval(result)
    expected = np.ones((3, 4)) + increment
    assert np.allclose(evaluated, expected), "update_add should return the updated tensor value"


@pytest.mark.skipif(K.backend() == 'theano', reason='theano returns tuples for update ops')
def test_update_sub_returns_tensor():
    """Test that update_sub operations return tensors, not ops"""
    x = K.variable(np.ones((3, 4)))
    decrement = np.random.random((3, 4))
    
    result = K.update_sub(x, decrement)
    
    # Should be able to evaluate the result directly
    evaluated = K.eval(result)
    expected = np.ones((3, 4)) - decrement
    assert np.allclose(evaluated, expected), "update_sub should return the updated tensor value"


def test_print_tensor_with_symbolic_decorator():
    """Test that print_tensor works with @symbolic decorator"""
    x = K.placeholder((2, 2))
    
    # This should not raise an error due to @symbolic decorator
    result = K.print_tensor(x, 'test message')
    
    # Should be able to create a function with it
    fn = K.function([x], [result])
    
    # Should be able to call the function
    input_val = np.ones((2, 2))
    output = fn([input_val])
    
    # Output should match input (print_tensor returns unchanged tensor)
    assert np.allclose(output[0], input_val), "print_tensor should return unchanged tensor"