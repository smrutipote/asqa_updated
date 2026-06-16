import pytest
import numpy as np
from keras.models import Model
from keras.layers import Input, Dense, Lambda
from keras import backend as K


class NonMaskingLayer(Dense):
    """A layer that explicitly does not support masking"""
    def __init__(self, *args, **kwargs):
        super(NonMaskingLayer, self).__init__(*args, **kwargs)
        self.supports_masking = False
    
    def compute_mask(self, inputs, mask=None):
        # This should raise an error if called on a non-masking layer
        raise NotImplementedError("This layer does not support masking")


def test_clone_functional_model_with_non_masking_layer():
    """Test that cloning a model with non-masking layers doesn't call compute_mask"""
    # Create input
    input_tensor = Input(shape=(10,))
    
    # Create a non-masking layer
    non_masking_layer = NonMaskingLayer(5, name='non_masking')
    
    # Build model
    x = non_masking_layer(input_tensor)
    output = Dense(1)(x)
    
    original_model = Model(inputs=input_tensor, outputs=output)
    
    # This should not raise an error - the bug would cause compute_mask to be called
    # on the non-masking layer, which would raise NotImplementedError
    from keras.models import _clone_functional_model
    cloned_model = _clone_functional_model(original_model)
    
    # Verify the cloned model works
    test_input = np.random.random((1, 10))
    original_output = original_model.predict(test_input)
    cloned_output = cloned_model.predict(test_input)
    
    # Outputs should be different (different weights) but both should work
    assert original_output.shape == cloned_output.shape


def test_clone_functional_model_with_multiple_non_masking_layers():
    """Test cloning with multiple non-masking layers in sequence"""
    input_tensor = Input(shape=(10,))
    
    # Chain multiple non-masking layers
    x = NonMaskingLayer(8, name='non_masking_1')(input_tensor)
    x = NonMaskingLayer(6, name='non_masking_2')(x)
    x = NonMaskingLayer(4, name='non_masking_3')(x)
    output = Dense(1)(x)
    
    original_model = Model(inputs=input_tensor, outputs=output)
    
    # This should not raise NotImplementedError
    from keras.models import _clone_functional_model
    cloned_model = _clone_functional_model(original_model)
    
    # Verify functionality
    test_input = np.random.random((2, 10))
    original_output = original_model.predict(test_input)
    cloned_output = cloned_model.predict(test_input)
    
    assert original_output.shape == (2, 1)
    assert cloned_output.shape == (2, 1)


def test_clone_functional_model_mixed_masking_support():
    """Test cloning with mix of masking and non-masking layers"""
    input_tensor = Input(shape=(10,))
    
    # Regular Dense layer (supports masking)
    x = Dense(8, name='masking_layer')(input_tensor)
    
    # Non-masking layer
    x = NonMaskingLayer(6, name='non_masking_layer')(x)
    
    # Another regular layer
    output = Dense(1, name='final_layer')(x)
    
    original_model = Model(inputs=input_tensor, outputs=output)
    
    # Should not raise error despite mixed layer types
    from keras.models import _clone_functional_model
    cloned_model = _clone_functional_model(original_model)
    
    # Test with actual data
    test_input = np.random.random((3, 10))
    original_output = original_model.predict(test_input)
    cloned_output = cloned_model.predict(test_input)
    
    assert original_output.shape == cloned_output.shape == (3, 1)


def test_clone_functional_model_with_lambda_layer():
    """Test cloning with Lambda layer which typically doesn't support masking"""
    input_tensor = Input(shape=(10,))
    
    # Lambda layer typically has supports_masking = False
    lambda_layer = Lambda(lambda x: K.square(x), name='square_layer')
    lambda_layer.supports_masking = False
    
    x = lambda_layer(input_tensor)
    output = Dense(1)(x)
    
    original_model = Model(inputs=input_tensor, outputs=output)
    
    # Should not fail even with Lambda layer
    from keras.models import _clone_functional_model
    cloned_model = _clone_functional_model(original_model)
    
    test_input = np.random.random((1, 10))
    original_output = original_model.predict(test_input)
    cloned_output = cloned_model.predict(test_input)
    
    assert original_output.shape == cloned_output.shape