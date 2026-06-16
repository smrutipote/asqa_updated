import pytest
from unittest.mock import Mock, patch
from thefuck.rules.no_command import match


def test_match_returns_false_when_command_exists():
    """Test that match returns False when the command exists in PATH"""
    command = Mock()
    command.script_parts = ['ls']
    command.stderr = 'ls: not found'
    
    with patch('thefuck.rules.no_command.which') as mock_which, \
         patch('thefuck.rules.no_command.get_close_matches') as mock_matches:
        mock_which.return_value = '/bin/ls'  # Command exists
        mock_matches.return_value = ['ls', 'lss']
        
        result = match(command)
        assert result is False


def test_match_returns_true_when_command_not_found_and_has_close_matches():
    """Test that match returns True when command doesn't exist but has close matches"""
    command = Mock()
    command.script_parts = ['lss']
    command.stderr = 'lss: not found'
    
    with patch('thefuck.rules.no_command.which') as mock_which, \
         patch('thefuck.rules.no_command.get_close_matches') as mock_matches:
        mock_which.return_value = None  # Command doesn't exist
        mock_matches.return_value = ['ls', 'less']
        
        result = match(command)
        assert result is True


def test_match_returns_false_when_no_not_found_in_stderr():
    """Test that match returns False when 'not found' is not in stderr"""
    command = Mock()
    command.script_parts = ['nonexistent']
    command.stderr = 'some other error'
    
    with patch('thefuck.rules.no_command.which') as mock_which, \
         patch('thefuck.rules.no_command.get_close_matches') as mock_matches:
        mock_which.return_value = None
        mock_matches.return_value = ['existing']
        
        result = match(command)
        assert result is False


def test_match_returns_false_when_no_close_matches():
    """Test that match returns False when there are no close matches"""
    command = Mock()
    command.script_parts = ['xyznonsense']
    command.stderr = 'xyznonsense: not found'
    
    with patch('thefuck.rules.no_command.which') as mock_which, \
         patch('thefuck.rules.no_command.get_close_matches') as mock_matches:
        mock_which.return_value = None
        mock_matches.return_value = []
        
        result = match(command)
        assert result is False


def test_match_handles_empty_script_parts():
    """Test that match handles empty script_parts gracefully"""
    command = Mock()
    command.script_parts = []
    command.stderr = 'not found'
    
    with patch('thefuck.rules.no_command.which') as mock_which, \
         patch('thefuck.rules.no_command.get_close_matches') as mock_matches:
        mock_which.side_effect = IndexError()
        mock_matches.return_value = []
        
        with pytest.raises(IndexError):
            match(command)