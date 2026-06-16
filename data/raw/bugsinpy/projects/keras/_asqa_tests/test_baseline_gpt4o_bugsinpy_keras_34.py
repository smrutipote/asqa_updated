import unittest
import types
from keras.utils.data_utils import Sequence
from keras.engine import training

class DummySequence(Sequence):
    def __init__(self, data):
        self.data = data
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return self.data[idx]

class DummyModel(training.Model):
    def __init__(self):
        super().__init__()

class TestSequenceIteration(unittest.TestCase):
    def test_sequence_iter_returns_infinite_generator(self):
        seq = DummySequence([1, 2, 3])
        it = iter(seq)
        # Check that the iterator yields the sequence repeatedly
        results = [next(it) for _ in range(10)]
        expected = [1, 2, 3, 1, 2, 3, 1, 2, 3, 1]
        self.assertEqual(results, expected)

    def test_model_training_generator_wrapping(self):
        seq = DummySequence([1, 2, 3])
        # Simulate the logic in training.py where if input is Sequence, it is wrapped with iter()
        if isinstance(seq, Sequence):
            gen = iter(seq)
        else:
            gen = seq
        # The generator should be an iterator
        self.assertTrue(hasattr(gen, '__next__'))
        # It should yield the sequence repeatedly
        results = [next(gen) for _ in range(6)]
        expected = [1, 2, 3, 1, 2, 3]
        self.assertEqual(results, expected)

if __name__ == '__main__':
    unittest.main()
