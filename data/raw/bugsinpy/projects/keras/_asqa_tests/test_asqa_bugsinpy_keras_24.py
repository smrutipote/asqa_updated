import pytest
import tensorflow as tf
import numpy as np
from keras.callbacks import TensorBoard
from keras.models import Model
from keras.layers import Input, Dense, Lambda
import tempfile
import os


def test_tensorboard_callback_with_multi_output_layer():
    """Test TensorBoard callback handles layers with multiple outputs correctly."""
    
    # Create a temporary directory for TensorBoard logs
    log_dir = tempfile.mkdtemp()
    
    try:
        # Create a model with a layer that has multiple outputs
        input_layer = Input(shape=(10,))
        dense = Dense(5, name='test_dense')(input_layer)
        
        # Create a lambda layer that splits the output into multiple tensors
        def split_outputs(x):
            return [x[:, :2], x[:, 2:]]
        
        multi_output_layer = Lambda(split_outputs, name='multi_output_layer')(dense)
        
        # Create model
        model = Model(inputs=input_layer, outputs=multi_output_layer)
        model.compile(optimizer='adam', loss='mse')
        
        # Create TensorBoard callback with histogram_freq > 0 to trigger the bug
        tensorboard_callback = TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            write_graph=True
        )
        
        # Prepare some dummy data
        x_train = np.random.random((32, 10))
        y_train = [np.random.random((32, 2)), np.random.random((32, 3))]
        
        # This should fail with the original code because it tries to call
        # tf.summary.histogram on a list of tensors instead of individual tensors
        model.fit(
            x_train, 
            y_train, 
            epochs=1, 
            batch_size=16,
            callbacks=[tensorboard_callback],
            verbose=0
        )
        
        # If we get here without an exception, the fix is working
        assert True
        
    except Exception as e:
        # The original code should fail here with an error related to
        # trying to create a histogram summary from a list of tensors
        if "list" in str(e).lower() or "tensor" in str(e).lower():
            pytest.fail(f"TensorBoard callback failed to handle multi-output layer: {e}")
        else:
            # Re-raise unexpected exceptions
            raise e
    
    finally:
        # Clean up temporary directory
        import shutil
        if os.path.exists(log_dir):
            shutil.rmtree(log_dir)


def test_tensorboard_callback_with_single_output_layer():
    """Test TensorBoard callback still works correctly with single output layers."""
    
    log_dir = tempfile.mkdtemp()
    
    try:
        # Create a simple model with single outputs
        input_layer = Input(shape=(10,))
        dense = Dense(5, name='single_output_layer')(input_layer)
        output = Dense(1, name='output_layer')(dense)
        
        model = Model(inputs=input_layer, outputs=output)
        model.compile(optimizer='adam', loss='mse')
        
        tensorboard_callback = TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            write_graph=True
        )
        
        x_train = np.random.random((32, 10))
        y_train = np.random.random((32, 1))
        
        # This should work fine with both original and fixed code
        model.fit(
            x_train, 
            y_train, 
            epochs=1, 
            batch_size=16,
            callbacks=[tensorboard_callback],
            verbose=0
        )
        
        assert True
        
    finally:
        import shutil
        if os.path.exists(log_dir):
            shutil.rmtree(log_dir)