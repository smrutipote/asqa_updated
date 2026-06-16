import unittest
from keras.engine import network
from keras.layers import Input, Dense
from keras.models import Model
import tensorflow as tf

class TestNetworkNodeProcessing(unittest.TestCase):
    def test_unprocessed_nodes_handling(self):
        # Create a simple model config with layers and nodes out of order
        config = {
            'name': 'test_model',
            'layers': [
                {
                    'name': 'dense_1',
                    'class_name': 'Dense',
                    'config': {'units': 1, 'activation': 'linear'},
                    'inbound_nodes': [[['input_1', 0, 0, {}]]]
                },
                {
                    'name': 'input_1',
                    'class_name': 'InputLayer',
                    'config': {'batch_input_shape': (None, 1), 'dtype': 'float32', 'sparse': False, 'name': 'input_1'},
                    'inbound_nodes': []
                }
            ],
            'input_layers': [['input_1', 0, 0]],
            'output_layers': [['dense_1', 0, 0]]
        }

        # The layers are intentionally out of order to test unprocessed_nodes logic
        # The 'dense_1' layer depends on 'input_1' which is defined after it

        # Create the network
        net = network.Network.from_config(config)

        # Check that the network input and output tensors are correctly set
        self.assertEqual(len(net.inputs), 1)
        self.assertEqual(len(net.outputs), 1)
        self.assertEqual(net.inputs[0].name.split(':')[0], 'input_1')

        # Check that the output tensor shape matches expected
        self.assertEqual(net.outputs[0].shape.as_list(), [None, 1])

if __name__ == '__main__':
    unittest.main()
