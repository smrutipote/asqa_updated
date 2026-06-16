import pytest
import numpy as np
from keras.utils import Sequence
from keras.models import Sequential
from keras.layers import Dense
from keras.optimizers import SGD


class TestSequence(Sequence):
    def __init__(self, x_data, y_data, batch_size=32):
        self.x_data = x_data
        self.y_data = y_data
        self.batch_size = batch_size
        self.epoch_count = 0
        self.iteration_count = 0
    
    def __len__(self):
        return int(np.ceil(len(self.x_data) / float(self.batch_size)))
    
    def __getitem__(self, idx):
        self.iteration_count += 1
        batch_x = self.x_data[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_y = self.y_data[idx * self.batch_size:(idx + 1) * self.batch_size]
        return batch_x, batch_y
    
    def on_epoch_end(self):
        self.epoch_count += 1


def test_sequence_infinite_iteration_bug():
    """Test that Sequence.__iter__ creates infinite loop causing memory issues"""
    # Create simple test data
    x_data = np.random.random((100, 10))
    y_data = np.random.random((100, 1))
    
    # Create test sequence
    test_seq = TestSequence(x_data, y_data, batch_size=10)
    
    # Create simple model
    model = Sequential([
        Dense(5, input_shape=(10,), activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=SGD(lr=0.01), loss='mse')
    
    # The bug: fit_generator with Sequence will create infinite iterator
    # This should only iterate through the sequence once per epoch, but the
    # __iter__ method creates an infinite loop
    try:
        # This will hang indefinitely due to the infinite iterator
        # We limit steps to catch the bug
        model.fit_generator(
            test_seq,
            steps_per_epoch=len(test_seq),
            epochs=1,
            verbose=0
        )
        
        # If we reach here, check that iteration count is reasonable
        # With the bug, iteration_count will be much higher than expected
        expected_iterations = len(test_seq)  # Should be 10 (100 samples / 10 batch_size)
        
        # The bug causes infinite iteration, so iteration_count will be excessive
        assert test_seq.iteration_count == expected_iterations, f"Expected {expected_iterations} iterations, got {test_seq.iteration_count}"
        
    except Exception as e:
        # If it hangs or crashes, that's also evidence of the bug
        pytest.fail(f"Training failed due to infinite iteration bug: {e}")


def test_sequence_evaluate_generator_infinite_loop():
    """Test that evaluate_generator also suffers from infinite iteration"""
    x_data = np.random.random((50, 5))
    y_data = np.random.random((50, 1))
    
    test_seq = TestSequence(x_data, y_data, batch_size=5)
    
    model = Sequential([Dense(1, input_shape=(5,))])
    model.compile(optimizer='sgd', loss='mse')
    
    # The evaluate_generator should also have the infinite iteration bug
    try:
        model.evaluate_generator(
            test_seq,
            steps=len(test_seq),
            verbose=0
        )
        
        # Check iteration count - should be exactly len(test_seq) = 10
        expected_iterations = len(test_seq)
        assert test_seq.iteration_count == expected_iterations, f"Expected {expected_iterations} iterations, got {test_seq.iteration_count}"
        
    except Exception as e:
        pytest.fail(f"Evaluation failed due to infinite iteration bug: {e}")


def test_sequence_predict_generator_infinite_loop():
    """Test that predict_generator also suffers from infinite iteration"""
    x_data = np.random.random((30, 3))
    y_data = np.random.random((30, 1))
    
    test_seq = TestSequence(x_data, y_data, batch_size=3)
    
    model = Sequential([Dense(1, input_shape=(3,))])
    model.compile(optimizer='sgd', loss='mse')
    
    try:
        model.predict_generator(
            test_seq,
            steps=len(test_seq),
            verbose=0
        )
        
        # Check iteration count - should be exactly len(test_seq) = 10
        expected_iterations = len(test_seq)
        assert test_seq.iteration_count == expected_iterations, f"Expected {expected_iterations} iterations, got {test_seq.iteration_count}"
        
    except Exception as e:
        pytest.fail(f"Prediction failed due to infinite iteration bug: {e}")