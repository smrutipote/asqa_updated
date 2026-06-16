import pytest
from unittest.mock import Mock
from thefuck.types import SortedCorrectedCommandsSequence


def test_realise_with_empty_cached_list():
    """Test that _realise handles empty _cached list without error"""
    # Create a mock corrected command
    mock_command = Mock()
    mock_command.priority = 1
    
    # Create a mock generator that yields commands
    def mock_commands_generator():
        yield mock_command
    
    # Create instance with empty _cached list
    sequence = SortedCorrectedCommandsSequence(mock_commands_generator(), Mock())
    sequence._cached = []  # This is the problematic state
    sequence._realised = False
    
    # Mock the _remove_duplicates method to return the command
    sequence._remove_duplicates = Mock(return_value=[mock_command])
    
    # This should not raise an IndexError when _cached is empty
    sequence._realise()
    
    # Verify the result - should contain the command from generator
    assert len(sequence._cached) == 1
    assert sequence._cached[0] == mock_command
    assert sequence._realised == True


def test_realise_with_non_empty_cached_list():
    """Test that _realise works correctly when _cached has items"""
    # Create mock corrected commands
    first_command = Mock()
    first_command.priority = 5
    
    second_command = Mock()
    second_command.priority = 1
    
    # Create a mock generator
    def mock_commands_generator():
        yield second_command
    
    # Create instance with non-empty _cached list
    sequence = SortedCorrectedCommandsSequence(mock_commands_generator(), Mock())
    sequence._cached = [first_command]  # Pre-existing command
    sequence._realised = False
    
    # Mock the _remove_duplicates method
    sequence._remove_duplicates = Mock(return_value=[second_command])
    
    # Call _realise
    sequence._realise()
    
    # Verify the result - first command should be preserved, second should be sorted
    assert len(sequence._cached) == 2
    assert sequence._cached[0] == first_command  # Original first command preserved
    assert sequence._cached[1] == second_command  # New command added and sorted
    assert sequence._realised == True