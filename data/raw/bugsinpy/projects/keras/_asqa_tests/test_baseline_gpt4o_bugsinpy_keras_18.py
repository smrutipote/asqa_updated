import unittest
import tensorflow as tf
import numpy as np
from keras import backend as K
from keras.layers import Input, Dense
from keras.models import Model

class TestFunctionRunMetadata(unittest.TestCase):
    def test_run_metadata_passed_and_raises_on_old_tf(self):
        # Build a simple model
        inputs = Input(shape=(2,))
        outputs = Dense(1)(inputs)
        model = Model(inputs, outputs)

        # Compile the model
        model.compile(optimizer='sgd', loss='mse')

        # Prepare input data
        x = np.array([[1., 2.], [3., 4.]])
        y = np.array([[1.], [2.]])

        # Prepare run_metadata and run_options
        run_metadata = tf.RunMetadata()
        run_options = tf.RunOptions()

        # Patch the K.function to pass run_metadata and run_options
        # We simulate the session_kwargs with run_metadata and run_options
        # This requires accessing the private _function attribute

        # Create a Keras function with run_metadata and run_options
        # We do this by creating a K.function and then patching its session_kwargs
        f = K.function([model.input], [model.output],
                       session_kwargs={'options': run_options, 'run_metadata': run_metadata})

        # Run the function and check that run_metadata is passed
        # We cannot directly check internals, but we can check that no error is raised
        try:
            output = f([x])
        except Exception as e:
            self.fail(f"Function call with run_metadata raised an exception: {e}")

        # Now test that with an old TF version (<1.10), passing run_metadata and symbolic inputs raises
        # We simulate this by monkeypatching tf.__version__
        import keras.backend.tensorflow_backend as tf_backend
        original_version = tf.__version__
        try:
            tf.__version__ = '1.9.0'
            # Create a new function with run_metadata
            f_old = K.function([model.input], [model.output],
                               session_kwargs={'options': run_options, 'run_metadata': run_metadata})
            # Calling f_old with symbolic inputs should raise ValueError
            with self.assertRaises(ValueError) as context:
                f_old([model.input])
            self.assertIn('tensorflow 1.10 or higher', str(context.exception))
        finally:
            tf.__version__ = original_version

if __name__ == '__main__':
    unittest.main()
