import pytest
import numpy as np
from keras.models import Sequential
from keras.layers import Dense, Input
from keras.engine.sequential import Sequential as SequentialEngine


def test_sequential_config_serialization_deserialization():
    """Test that Sequential model config serialization/deserialization preserves build state"""
    # Create a Sequential model without explicit input layer
    model = Sequential(name='test_model')
    model.add(Dense(10, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    
    # Build the model with specific input shape
    input_shape = (None, 5)
    model.build(input_shape)
    
    # Get config and recreate model
    config = model.get_config()
    recreated_model = Sequential.from_config(config)
    
    # The recreated model should have the same build state
    assert recreated_model.built == model.built
    assert recreated_model.inputs is not None
    assert recreated_model.outputs is not None
    
    # Test that both models can make predictions with same input
    test_input = np.random.random((1, 5))
    original_output = model.predict(test_input)
    recreated_output = recreated_model.predict(test_input)
    
    # Outputs should have same shape (weights will be different due to random init)
    assert original_output.shape == recreated_output.shape


def test_sequential_config_format_change():
    """Test that config format includes model name and build_input_shape"""
    model = Sequential(name='my_sequential_model')
    model.add(Dense(5, activation='relu'))
    
    # Build with specific input shape
    input_shape = (None, 3)
    model.build(input_shape)
    
    config = model.get_config()
    
    # New format should include name and build_input_shape
    assert 'name' in config
    assert 'layers' in config
    assert 'build_input_shape' in config
    assert config['name'] == 'my_sequential_model'
    assert config['build_input_shape'] == input_shape


def test_sequential_from_config_with_build_input_shape():
    """Test from_config properly handles build_input_shape"""
    # Create config in new format
    config = {
        'name': 'test_model',
        'build_input_shape': (None, 4),
        'layers': [
            {
                'class_name': 'Dense',
                'config': {
                    'units': 8,
                    'activation': 'relu',
                    'name': 'dense_1'
                }
            },
            {
                'class_name': 'Dense', 
                'config': {
                    'units': 1,
                    'activation': 'sigmoid',
                    'name': 'dense_2'
                }
            }
        ]
    }
    
    model = Sequential.from_config(config)
    
    # Model should be built and ready for prediction
    assert model.built
    assert model.inputs is not None
    assert model.outputs is not None
    assert model.name == 'test_model'
    
    # Should be able to predict without additional building
    test_input = np.random.random((1, 4))
    output = model.predict(test_input)
    assert output.shape == (1, 1)


def test_sequential_config_backward_compatibility():
    """Test that old config format still works"""
    # Old format config (list of layer configs)
    old_config = [
        {
            'class_name': 'Dense',
            'config': {
                'units': 3,
                'activation': 'relu',
                'name': 'dense_1'
            }
        }
    ]
    
    # This should work but will fail with the new from_config implementation
    model = Sequential.from_config(old_config)
    assert len(model.layers) == 1
    assert model.layers[0].units == 3