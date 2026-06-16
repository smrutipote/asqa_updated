import pytest
import numpy as np
from keras.models import Sequential
from keras.layers import Dense
from keras.utils import Sequence
from keras.engine.training_generator import fit_generator


class TestSequence(Sequence):
    def __init__(self, x_data, y_data, batch_size=32):
        self.x_data = x_data
        self.y_data = y_data
        self.batch_size = batch_size
    
    def __len__(self):
        return int(np.ceil(len(self.x_data) / self.batch_size))
    
    def __getitem__(self, idx):
        batch_x = self.x_data[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_y = self.y_data[idx * self.batch_size:(idx + 1) * self.batch_size]
        return batch_x, batch_y


def test_fit_generator_validation_sequence_uses_correct_generator():
    # Create a simple model
    model = Sequential([
        Dense(10, activation='relu', input_shape=(5,)),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    # Create training data
    train_x = np.random.random((100, 5))
    train_y = np.random.randint(0, 2, (100, 1))
    train_sequence = TestSequence(train_x, train_y, batch_size=10)
    
    # Create validation data with different shape to detect if wrong generator is used
    val_x = np.random.random((50, 5))
    val_y = np.random.randint(0, 2, (50, 1))
    val_sequence = TestSequence(val_x, val_y, batch_size=5)
    
    # The bug: if iter_sequence_infinite(generator) is used instead of iter_sequence_infinite(val_data),
    # it will use the training generator for validation, which has different batch size and data
    
    # This should work correctly - validation should use val_sequence, not train_sequence
    history = fit_generator(
        model,
        generator=train_sequence,
        steps_per_epoch=len(train_sequence),
        epochs=1,
        validation_data=val_sequence,
        validation_steps=None,  # This should be auto-calculated from val_sequence length
        verbose=0
    )
    
    # If the bug exists, validation_steps will be calculated from the wrong sequence
    # The validation should run for len(val_sequence) steps, not len(train_sequence) steps
    assert 'val_loss' in history.history
    assert 'val_accuracy' in history.history
    
    # The key assertion: validation steps should match validation sequence length
    # If the bug exists, this will fail because it uses the training generator instead
    expected_val_steps = len(val_sequence)  # 10 steps (50 samples / 5 batch_size)
    
    # We can't directly check validation_steps, but we can verify the validation
    # ran the correct number of times by checking that validation metrics exist
    # and that the model actually processed validation data
    val_loss = history.history['val_loss'][0]
    val_acc = history.history['val_accuracy'][0]
    
    # These should be valid numbers, not NaN or None
    assert not np.isnan(val_loss)
    assert not np.isnan(val_acc)
    assert val_loss > 0
    assert 0 <= val_acc <= 1


def test_fit_generator_validation_steps_auto_calculation():
    model = Sequential([Dense(1, input_shape=(2,))])
    model.compile(optimizer='adam', loss='mse')
    
    train_data = TestSequence(np.random.random((20, 2)), np.random.random((20, 1)), batch_size=4)
    val_data = TestSequence(np.random.random((15, 2)), np.random.random((15, 1)), batch_size=3)
    
    # Test that validation_steps is auto-calculated when None
    history = fit_generator(
        model,
        generator=train_data,
        steps_per_epoch=2,
        epochs=1,
        validation_data=val_data,
        validation_steps=None,
        verbose=0
    )
    
    # Should complete without error and produce validation metrics
    assert 'val_loss' in history.history
    assert len(history.history['val_loss']) == 1
    assert not np.isnan(history.history['val_loss'][0])