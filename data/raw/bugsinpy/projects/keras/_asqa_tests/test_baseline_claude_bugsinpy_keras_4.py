import tensorflow as tf
import keras
from keras import backend as K
from keras.optimizers import TFOptimizer
from keras.layers import Dense
from keras.models import Sequential
import numpy as np
import pytest


class TestTFOptimizerComputeGradients:
    """Test suite for TFOptimizer compute_gradients parameter handling."""
    
    def setup_method(self):
        """Setup test environment."""
        # Clear any existing session
        K.clear_session()
        
        # Create a simple model
        self.model = Sequential([
            Dense(10, input_shape=(5,), activation='relu'),
            Dense(1, activation='sigmoid')
        ])
        
        # Create sample data
        self.x_train = np.random.random((100, 5))
        self.y_train = np.random.randint(0, 2, (100, 1))
        
    def test_tfoptimizer_with_positional_params(self):
        """Test that TFOptimizer works with positional parameter passing."""
        # Create TensorFlow optimizer
        tf_opt = tf.train.AdamOptimizer(learning_rate=0.001)
        
        # Wrap in Keras TFOptimizer
        keras_opt = TFOptimizer(tf_opt)
        
        # Compile model
        self.model.compile(
            optimizer=keras_opt,
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        # This should work without errors
        history = self.model.fit(
            self.x_train, self.y_train,
            epochs=1,
            batch_size=32,
            verbose=0
        )
        
        assert len(history.history['loss']) == 1
        assert history.history['loss'][0] is not None
        
    def test_tfoptimizer_compute_gradients_signature(self):
        """Test the compute_gradients method signature compatibility."""
        tf_opt = tf.train.AdamOptimizer(learning_rate=0.001)
        keras_opt = TFOptimizer(tf_opt)
        
        # Create a simple loss and variables
        with tf.Session() as sess:
            var1 = tf.Variable([1.0, 2.0], name='var1')
            var2 = tf.Variable([3.0, 4.0], name='var2')
            loss = tf.reduce_sum(var1 * var2)
            
            # Test that both calling styles work
            # Original style (positional)
            try:
                grads1 = tf_opt.compute_gradients(loss, [var1, var2])
                assert grads1 is not None
            except TypeError as e:
                pytest.fail(f"Positional parameter style failed: {e}")
                
            # New style (keyword)
            try:
                grads2 = tf_opt.compute_gradients(loss, var_list=[var1, var2])
                assert grads2 is not None
            except TypeError as e:
                pytest.fail(f"Keyword parameter style failed: {e}")
                
    def test_tfoptimizer_backward_compatibility(self):
        """Test that the change maintains backward compatibility."""
        # This test verifies that existing code using TFOptimizer still works
        tf_opt = tf.train.GradientDescentOptimizer(learning_rate=0.01)
        keras_opt = TFOptimizer(tf_opt)
        
        # Create variables and loss
        with tf.Session() as sess:
            x = tf.Variable([1.0], name='x')
            loss = x * x
            
            # Simulate what get_updates does internally
            params = [x]
            
            # This should work with the new implementation
            try:
                grads = keras_opt.optimizer.compute_gradients(loss, var_list=params)
                assert grads is not None
                assert len(grads) == 1
            except Exception as e:
                pytest.fail(f"TFOptimizer get_updates simulation failed: {e}")
                
    def test_multiple_optimizers_compatibility(self):
        """Test compatibility with different TensorFlow optimizers."""
        optimizers_to_test = [
            tf.train.AdamOptimizer(0.001),
            tf.train.GradientDescentOptimizer(0.01),
            tf.train.RMSPropOptimizer(0.001),
            tf.train.AdagradOptimizer(0.01)
        ]
        
        for tf_opt in optimizers_to_test:
            keras_opt = TFOptimizer(tf_opt)
            
            # Test with a fresh model for each optimizer
            model = Sequential([
                Dense(5, input_shape=(3,), activation='relu'),
                Dense(1)
            ])
            
            model.compile(
                optimizer=keras_opt,
                loss='mse'
            )
            
            # Generate small dataset
            x_test = np.random.random((10, 3))
            y_test = np.random.random((10, 1))
            
            # This should work without errors
            try:
                model.fit(x_test, y_test, epochs=1, verbose=0)
            except Exception as e:
                pytest.fail(f"Failed with optimizer {type(tf_opt).__name__}: {e}")
                
    def teardown_method(self):
        """Clean up after each test."""
        K.clear_session()


if __name__ == '__main__':
    pytest.main([__file__])