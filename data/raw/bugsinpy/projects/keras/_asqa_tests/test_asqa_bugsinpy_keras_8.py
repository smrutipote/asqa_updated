import pytest
import numpy as np
from keras.engine.network import Network
from keras.layers import Input, Dense
from keras.models import Model


def test_network_from_config_with_missing_inbound_nodes():
    """Test that Network.from_config raises LookupError when inbound nodes are missing"""
    
    # Create a simple model first to get a valid config structure
    input_layer = Input(shape=(10,), name='input_1')
    dense1 = Dense(5, name='dense_1')(input_layer)
    dense2 = Dense(3, name='dense_2')(dense1)
    model = Model(inputs=input_layer, outputs=dense2)
    
    # Get the config and modify it to create an invalid state
    config = model.get_config()
    
    # Manipulate the config to create a scenario where a layer references
    # an inbound node that doesn't exist yet
    # We'll modify the inbound node index to point to a non-existent node
    for layer_config in config['layers']:
        if layer_config['name'] == 'dense_2':
            # Point to a non-existent inbound node (index 1 instead of 0)
            layer_config['inbound_nodes'][0][0][2] = 1  # inbound_node_index
    
    # This should raise LookupError due to the bug in the diff
    with pytest.raises(LookupError):
        Network.from_config(config)


def test_network_from_config_circular_dependency():
    """Test Network.from_config with circular dependencies between layers"""
    
    # Create a config that has circular dependencies
    config = {
        'name': 'test_model',
        'layers': [
            {
                'name': 'input_1',
                'class_name': 'InputLayer',
                'config': {'batch_input_shape': [None, 10], 'dtype': 'float32', 'sparse': False, 'name': 'input_1'},
                'inbound_nodes': []
            },
            {
                'name': 'dense_1',
                'class_name': 'Dense',
                'config': {'units': 5, 'activation': 'linear', 'name': 'dense_1'},
                'inbound_nodes': [[['dense_2', 0, 0, {}]]]  # Points to dense_2 which doesn't exist yet
            },
            {
                'name': 'dense_2', 
                'class_name': 'Dense',
                'config': {'units': 3, 'activation': 'linear', 'name': 'dense_2'},
                'inbound_nodes': [[['dense_1', 0, 0, {}]]]  # Points to dense_1 creating circular dependency
            }
        ],
        'input_layers': [['input_1', 0, 0]],
        'output_layers': [['dense_2', 0, 0]]
    }
    
    # This should raise LookupError due to the circular dependency
    with pytest.raises(LookupError):
        Network.from_config(config)


def test_network_from_config_out_of_order_nodes():
    """Test Network.from_config when nodes reference future inbound nodes"""
    
    # Create a valid model config but with layers in wrong order
    config = {
        'name': 'test_model',
        'layers': [
            {
                'name': 'dense_2',  # This layer comes first but depends on dense_1
                'class_name': 'Dense', 
                'config': {'units': 3, 'activation': 'linear', 'name': 'dense_2'},
                'inbound_nodes': [[['dense_1', 1, 0, {}]]]  # References node index 1 of dense_1
            },
            {
                'name': 'input_1',
                'class_name': 'InputLayer',
                'config': {'batch_input_shape': [None, 10], 'dtype': 'float32', 'sparse': False, 'name': 'input_1'},
                'inbound_nodes': []
            },
            {
                'name': 'dense_1',
                'class_name': 'Dense',
                'config': {'units': 5, 'activation': 'linear', 'name': 'dense_1'},
                'inbound_nodes': [[['input_1', 0, 0, {}]]]  # Only creates node index 0
            }
        ],
        'input_layers': [['input_1', 0, 0]],
        'output_layers': [['dense_2', 0, 0]]
    }
    
    # This should raise LookupError because dense_2 references dense_1 node index 1 which doesn't exist
    with pytest.raises(LookupError):
        Network.from_config(config)