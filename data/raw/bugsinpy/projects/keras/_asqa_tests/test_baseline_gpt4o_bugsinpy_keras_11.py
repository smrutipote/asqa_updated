import unittest
import types
from keras.utils import Sequence
from keras.engine import training_generator
from keras.engine import training_utils

class DummySequence(Sequence):
    def __len__(self):
        return 10
    def __getitem__(self, idx):
        return idx

class DummyNonSequence:
    def __len__(self):
        return 10
    def __getitem__(self, idx):
        return idx

class DummySequenceLike:
    use_sequence_api = True
    def __len__(self):
        return 10
    def __getitem__(self, idx):
        return idx

class TestIsSequenceFunction(unittest.TestCase):
    def test_real_sequence(self):
        seq = DummySequence()
        self.assertTrue(training_utils.is_sequence(seq))

    def test_non_sequence(self):
        non_seq = DummyNonSequence()
        self.assertFalse(training_utils.is_sequence(non_seq))

    def test_sequence_like(self):
        seq_like = DummySequenceLike()
        self.assertTrue(training_utils.is_sequence(seq_like))

class TestFitGeneratorSequenceDetection(unittest.TestCase):
    def test_use_sequence_api_flag(self):
        seq = DummySequence()
        non_seq = DummyNonSequence()
        seq_like = DummySequenceLike()

        # The internal flag use_sequence_api should be True for sequences
        self.assertTrue(training_generator.is_sequence(seq))
        self.assertFalse(training_generator.is_sequence(non_seq))
        self.assertTrue(training_generator.is_sequence(seq_like))

if __name__ == '__main__':
    unittest.main()
