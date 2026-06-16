import tensorflow as tf
import keras
from keras.callbacks import TensorBoard
from keras.models import Model
from keras.layers import Input, Dense, Lambda
import tempfile
import os
import numpy as np

def test_tensorboard_multiple_outputs():
    """Test TensorBoard callback with layers that have multiple outputs."""
    
    # Create a temporary directory for logs
    log_dir = tempfile.mkdtemp()
    
    try:
        # Create a model with a layer that has multiple outputs
        inputs = Input(shape=(10,))
        x = Dense(5)(inputs)
        
        # Create a lambda layer that splits output into multiple tensors
        def split_layer(x):
            return [x[:, :2], x[:, 2:]]
        
        split_outputs = Lambda(split_layer)(x)
        
        # Create outputs from the split
        output1 = Dense(1, name='output1')(split_outputs[0])
        output2 = Dense(1, name='output2')(split_outputs[1])
        
        model = Model(inputs=inputs, outputs=[output1, output2])
        model.compile(optimizer='adam', loss='mse')
        
        # Create TensorBoard callback with histogram_freq > 0 to trigger the bug
        tensorboard_callback = TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            write_graph=True
        )
        
        # Generate some dummy data
        x_train = np.random.random((100, 10))
        y_train = [np.random.random((100, 1)), np.random.random((100, 1))]
        
        # This should not raise an error with the fix
        # Without the fix, this would fail when trying to create histograms
        # for layers with multiple outputs
        model.fit(
            x_train, y_train,
            epochs=2,
            batch_size=32,
            callbacks=[tensorboard_callback],
            verbose=0
        )
        
        # Test that the callback was able to handle multiple outputs
        assert tensorboard_callback.merged is not None
        
        print("Test passed: TensorBoard handled multiple outputs correctly")
        
    except Exception as e:
        print(f"Test failed with error: {e}")
        raise
    finally:
        # Clean up temporary directory
        import shutil
        if os.path.exists(log_dir):
            shutil.rmtree(log_dir)

def test_tensorboard_single_output():
    """Test TensorBoard callback with layers that have single outputs (regression test)."""
    
    log_dir = tempfile.mkdtemp()
    
    try:
        # Create a simple model with single outputs
        inputs = Input(shape=(10,))
        x = Dense(5)(inputs)
        outputs = Dense(1)(x)
        
        model = Model(inputs=inputs, outputs=outputs)
        model.compile(optimizer='adam', loss='mse')
        
        tensorboard_callback = TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            write_graph=True
        )
        
        x_train = np.random.random((100, 10))
        y_train = np.random.random((100, 1))
        
        model.fit(
            x_train, y_train,
            epochs=2,
            batch_size=32,
            callbacks=[tensorboard_callback],
            verbose=0
        )
        
        assert tensorboard_callback.merged is not None
        print("Test passed: TensorBoard handled single outputs correctly")
        
    except Exception as e:
        print(f"Test failed with error: {e}")
        raise
    finally:
        import shutil
        if os.path.exists(log_dir):
            shutil.rmtree(log_dir)

if __name__ == '__main__':
    test_tensorboard_single_output()
    test_tensorboard_multiple_outputs()