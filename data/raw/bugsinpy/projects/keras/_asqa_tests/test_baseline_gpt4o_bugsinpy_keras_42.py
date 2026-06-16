import unittest
import numpy as np
from keras.models import Sequential
from keras.layers import Dense
from keras.utils import Sequence

class DummySequence(Sequence):
    def __init__(self, length):
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # Return dummy data: inputs and targets
        x = np.ones((1, 10)) * idx
        y = np.ones((1, 1)) * idx
        return x, y

class DummyGenerator:
    def __iter__(self):
        for i in range(5):
            x = np.ones((1, 10)) * i
            y = np.ones((1, 1)) * i
            yield x, y

class TestFitGeneratorStepsPerEpoch(unittest.TestCase):
    def setUp(self):
        self.model = Sequential()
        self.model.add(Dense(1, input_shape=(10,)))
        self.model.compile(optimizer='sgd', loss='mse')

    def test_fit_generator_with_sequence_without_steps_per_epoch(self):
        seq = DummySequence(5)
        # Should use len(seq) as steps_per_epoch automatically
        history = self.model.fit_generator(seq, epochs=1, verbose=0)
        self.assertEqual(history.epoch, [0])

    def test_fit_generator_with_generator_without_steps_per_epoch_raises(self):
        gen = DummyGenerator()
        with self.assertRaises(ValueError) as cm:
            self.model.fit_generator(gen, epochs=1, verbose=0)
        self.assertIn('steps_per_epoch=None is only valid for a generator based on the `keras.utils.Sequence` class', str(cm.exception))

    def test_evaluate_generator_with_sequence_without_steps(self):
        seq = DummySequence(3)
        self.model.evaluate_generator(seq, verbose=0)  # Should not raise

    def test_evaluate_generator_with_generator_without_steps_raises(self):
        gen = DummyGenerator()
        with self.assertRaises(ValueError) as cm:
            self.model.evaluate_generator(gen, verbose=0)
        self.assertIn('steps=None is only valid for a generator based on the `keras.utils.Sequence` class', str(cm.exception))

    def test_predict_generator_with_sequence_without_steps(self):
        seq = DummySequence(4)
        self.model.predict_generator(seq, verbose=0)  # Should not raise

    def test_predict_generator_with_generator_without_steps_raises(self):
        gen = DummyGenerator()
        with self.assertRaises(ValueError) as cm:
            self.model.predict_generator(gen, verbose=0)
        self.assertIn('steps=None is only valid for a generator based on the `keras.utils.Sequence` class', str(cm.exception))

if __name__ == '__main__':
    unittest.main()
