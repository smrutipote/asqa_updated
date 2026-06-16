import unittest
from collections.abc import Sequence

# Mock classes and functions to simulate the environment
class DummySequence(Sequence):
    def __init__(self, length):
        self._length = length
    def __len__(self):
        return self._length
    def __getitem__(self, idx):
        return idx

def iter_sequence_infinite(seq):
    while True:
        for item in seq:
            yield item

def fit_generator(model, generator, validation_data=None, validation_steps=None):
    # Simplified version of the relevant snippet
    if validation_data:
        val_data = validation_data
        if isinstance(val_data, Sequence):
            val_enqueuer_gen = iter_sequence_infinite(val_data)
            validation_steps = validation_steps or len(val_data)
        else:
            val_enqueuer_gen = val_data
    else:
        val_enqueuer_gen = None
    return val_enqueuer_gen, validation_steps

class TestFitGenerator(unittest.TestCase):
    def test_validation_steps_set_correctly(self):
        seq = DummySequence(5)
        val_gen, val_steps = fit_generator(None, None, validation_data=seq, validation_steps=None)
        self.assertIsNotNone(val_gen)
        self.assertEqual(val_steps, 5)

    def test_validation_steps_not_overwritten(self):
        seq = DummySequence(5)
        val_gen, val_steps = fit_generator(None, None, validation_data=seq, validation_steps=10)
        self.assertIsNotNone(val_gen)
        self.assertEqual(val_steps, 10)

    def test_validation_data_not_sequence(self):
        val_data = [1, 2, 3]
        val_gen, val_steps = fit_generator(None, None, validation_data=val_data, validation_steps=None)
        self.assertEqual(val_gen, val_data)
        self.assertIsNone(val_steps)

if __name__ == '__main__':
    unittest.main()
