import unittest
import numpy as np
from keras.engine import sequential
from keras.layers import Dense

class TestSequentialConfig(unittest.TestCase):
    def test_get_config_and_from_config_preserves_build_input_shape(self):
        # Create a Sequential model with input shape
        model = sequential.Sequential(name='test_model')
        model.add(Dense(10, input_shape=(5,)))
        model.add(Dense(1))

        # Build the model explicitly
        model.build((None, 5))

        # Get config
        config = model.get_config()

        # Check that build_input_shape is in config
        self.assertIn('build_input_shape', config)
        self.assertEqual(config['build_input_shape'], (None, 5))

        # Recreate model from config
        new_model = sequential.Sequential.from_config(config)

        # The new model should have inputs defined (built)
        self.assertIsNotNone(new_model.inputs)
        self.assertEqual(new_model.inputs[0].shape.as_list(), [None, 5])

        # The new model should have the same config
        new_config = new_model.get_config()
        self.assertEqual(config, new_config)

    def test_old_batch_input_shape_removed(self):
        model = sequential.Sequential()
        model.add(Dense(10, input_shape=(5,)))
        model.build((None, 5))
        config = model.get_config()
        # batch_input_shape should not be in any layer config
        for layer_conf in config['layers']:
            self.assertNotIn('batch_input_shape', layer_conf['config'])

if __name__ == '__main__':
    unittest.main()
