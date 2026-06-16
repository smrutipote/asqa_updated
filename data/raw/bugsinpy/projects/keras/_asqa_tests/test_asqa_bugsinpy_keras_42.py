import pytest
import numpy as np
from keras.models import Sequential
from keras.layers import Dense
from keras.utils import Sequence


class DummySequence(Sequence):
    def __init__(self, batch_size=32, num_batches=10):
        self.batch_size = batch_size
        self.num_batches = num_batches
    
    def __len__(self):
        return self.num_batches
    
    def __getitem__(self, idx):
        x = np.random.random((self.batch_size, 10))
        y = np.random.random((self.batch_size, 1))
        return x, y


class DummyGenerator:
    def __init__(self, batch_size=32, num_batches=10):
        self.batch_size = batch_size
        self.num_batches = num_batches
        self.count = 0
    
    def __iter__(self):
        return self
    
    def __next__(self):
        if self.count >= self.num_batches:
            raise StopIteration
        self.count += 1
        x = np.random.random((self.batch_size, 10))
        y = np.random.random((self.batch_size, 1))
        return x, y


def create_model():
    model = Sequential([
        Dense(5, input_shape=(10,), activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


def test_fit_generator_with_sequence_no_steps_per_epoch():
    model = create_model()
    sequence = DummySequence(batch_size=16, num_batches=5)
    
    # This should work - steps_per_epoch should default to len(sequence)
    history = model.fit_generator(sequence, epochs=1, verbose=0)
    
    # Verify it actually trained for the expected number of steps
    assert len(history.history['loss']) == 1
    assert history.history['loss'][0] is not None


def test_fit_generator_with_regular_generator_no_steps_per_epoch():
    model = create_model()
    generator = DummyGenerator(batch_size=16, num_batches=5)
    
    # This should raise ValueError since steps_per_epoch is None for non-Sequence
    with pytest.raises(ValueError, match=r'`steps_per_epoch=None` is only valid for a generator based on the `keras.utils.Sequence` class'):
        model.fit_generator(generator, epochs=1, verbose=0)


def test_evaluate_generator_with_sequence_no_steps():
    model = create_model()
    sequence = DummySequence(batch_size=16, num_batches=5)
    
    # This should work - steps should default to len(sequence)
    results = model.evaluate_generator(sequence, verbose=0)
    
    # Should return loss and metrics
    assert len(results) == 2
    assert results[0] is not None  # loss
    assert results[1] is not None  # accuracy


def test_evaluate_generator_with_regular_generator_no_steps():
    model = create_model()
    generator = DummyGenerator(batch_size=16, num_batches=5)
    
    # This should raise ValueError since steps is None for non-Sequence
    with pytest.raises(ValueError, match=r'`steps=None` is only valid for a generator based on the `keras.utils.Sequence` class'):
        model.evaluate_generator(generator, verbose=0)


def test_predict_generator_with_sequence_no_steps():
    model = create_model()
    sequence = DummySequence(batch_size=16, num_batches=5)
    
    # This should work - steps should default to len(sequence)
    predictions = model.predict_generator(sequence, verbose=0)
    
    # Should return predictions with correct shape
    assert predictions.shape[0] == 16 * 5  # batch_size * num_batches
    assert predictions.shape[1] == 1


def test_predict_generator_with_regular_generator_no_steps():
    model = create_model()
    generator = DummyGenerator(batch_size=16, num_batches=5)
    
    # This should raise ValueError since steps is None for non-Sequence
    with pytest.raises(ValueError, match=r'`steps=None` is only valid for a generator based on the `keras.utils.Sequence` class'):
        model.predict_generator(generator, verbose=0)


def test_fit_generator_with_sequence_validation_no_validation_steps():
    model = create_model()
    train_sequence = DummySequence(batch_size=16, num_batches=5)
    val_sequence = DummySequence(batch_size=16, num_batches=3)
    
    # This should work - validation_steps should default to len(val_sequence)
    history = model.fit_generator(
        train_sequence, 
        epochs=1, 
        validation_data=val_sequence,
        verbose=0
    )
    
    # Should have validation metrics
    assert 'val_loss' in history.history
    assert len(history.history['val_loss']) == 1


def test_fit_generator_with_regular_generator_validation_no_validation_steps():
    model = create_model()
    train_sequence = DummySequence(batch_size=16, num_batches=5)
    val_generator = DummyGenerator(batch_size=16, num_batches=3)
    
    # This should raise ValueError since validation_steps is None for non-Sequence validation
    with pytest.raises(ValueError, match=r'`validation_steps=None` is only valid for a generator based on the `keras.utils.Sequence` class'):
        model.fit_generator(
            train_sequence,
            epochs=1,
            validation_data=val_generator,
            verbose=0
        )