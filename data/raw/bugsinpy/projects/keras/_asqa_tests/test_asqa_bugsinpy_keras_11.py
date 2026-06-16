import pytest
import numpy as np
from keras.engine.training_utils import is_sequence
from keras.utils.data_utils import Sequence


class MockSequenceLike:
    """A class that has all Sequence methods but doesn't inherit from Sequence"""
    
    def __init__(self, length=10):
        self.length = length
        self.data = [np.random.random((32, 10)) for _ in range(length)]
    
    def __getitem__(self, index):
        return self.data[index], np.random.random((32, 1))
    
    def __len__(self):
        return self.length
    
    def on_epoch_end(self):
        pass


class MockSequenceLikeWithFlag:
    """A class that has use_sequence_api flag but missing some Sequence methods"""
    
    use_sequence_api = True
    
    def __init__(self):
        pass
    
    def __getitem__(self, index):
        return np.random.random((32, 10)), np.random.random((32, 1))


class MockSequenceLikeIncomplete:
    """A class that has some but not all Sequence methods"""
    
    def __init__(self):
        pass
    
    def __getitem__(self, index):
        return np.random.random((32, 10)), np.random.random((32, 1))
    
    def __len__(self):
        return 10


class ActualSequence(Sequence):
    """Proper Sequence implementation"""
    
    def __init__(self, length=10):
        self.length = length
    
    def __getitem__(self, index):
        return np.random.random((32, 10)), np.random.random((32, 1))
    
    def __len__(self):
        return self.length


def test_is_sequence_with_actual_sequence():
    """Test that actual Sequence objects are detected correctly"""
    seq = ActualSequence()
    assert is_sequence(seq) == True


def test_is_sequence_with_use_sequence_api_flag():
    """Test that objects with use_sequence_api=True are detected as sequences"""
    mock_seq = MockSequenceLikeWithFlag()
    assert is_sequence(mock_seq) == True


def test_is_sequence_with_complete_interface():
    """Test that objects with complete Sequence interface are detected"""
    mock_seq = MockSequenceLike()
    # This should return True but the buggy implementation might fail
    # because it checks if all methods of Sequence() are present
    result = is_sequence(mock_seq)
    assert result == True


def test_is_sequence_with_incomplete_interface():
    """Test that objects with incomplete Sequence interface are not detected"""
    mock_seq = MockSequenceLikeIncomplete()
    # This should return False because on_epoch_end is missing
    result = is_sequence(mock_seq)
    assert result == False


def test_is_sequence_with_regular_object():
    """Test that regular objects are not detected as sequences"""
    regular_obj = object()
    assert is_sequence(regular_obj) == False


def test_is_sequence_with_none():
    """Test that None is not detected as a sequence"""
    assert is_sequence(None) == False


def test_is_sequence_with_list():
    """Test that regular lists are not detected as sequences"""
    regular_list = [1, 2, 3, 4, 5]
    assert is_sequence(regular_list) == False


def test_sequence_api_detection_edge_case():
    """Test edge case where dir() might behave unexpectedly"""
    class EdgeCaseSequence:
        use_sequence_api = False
        
        def __getitem__(self, index):
            return np.random.random((32, 10)), np.random.random((32, 1))
        
        def __len__(self):
            return 10
        
        def on_epoch_end(self):
            pass
    
    edge_seq = EdgeCaseSequence()
    # Should be True because it has all required methods, even though use_sequence_api is False
    result = is_sequence(edge_seq)
    assert result == True


def test_sequence_method_subset_check():
    """Test the subset check logic in is_sequence function"""
    # Create an empty Sequence to get its methods
    empty_seq = ActualSequence()
    sequence_methods = set(dir(empty_seq))
    
    # Test object that has all methods plus extra ones
    class ExtendedSequence(ActualSequence):
        def extra_method(self):
            pass
    
    extended_seq = ExtendedSequence()
    extended_methods = set(dir(extended_seq) + ['use_sequence_api'])
    
    # The subset check should pass
    assert sequence_methods.issubset(extended_methods)
    assert is_sequence(extended_seq) == True