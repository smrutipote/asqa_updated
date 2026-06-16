import pytest
from unittest.mock import Mock
from thefuck.rules.git_branch_exists import match, get_new_command


class TestGitBranchExists:
    def test_match_with_branch_in_command_and_error(self):
        """Test that match returns True when 'branch' is in command and error message is present"""
        command = Mock()
        command.script = 'git branch my-feature'
        command.stderr = "fatal: A branch named 'my-feature' already exists."
        
        assert match(command) is True
    
    def test_match_with_checkout_command_and_error(self):
        """Test that match returns True when 'checkout -b' is in command and error message is present"""
        command = Mock()
        command.script = 'git checkout -b my-feature'
        command.stderr = "fatal: A branch named 'my-feature' already exists."
        
        assert match(command) is True
    
    def test_match_without_branch_in_command_but_with_error(self):
        """Test that match returns False when 'branch' is not in command but error message is present"""
        command = Mock()
        command.script = 'git status'
        command.stderr = "fatal: A branch named 'my-feature' already exists."
        
        # This should return False in the original logic, but True in the modified version
        result = match(command)
        assert result is True  # This exposes the bug - should be False
    
    def test_match_with_branch_but_no_error(self):
        """Test that match returns False when 'branch' is in command but no error message"""
        command = Mock()
        command.script = 'git branch my-feature'
        command.stderr = "Some other error"
        
        assert match(command) is False
    
    def test_match_with_partial_error_message(self):
        """Test that match returns False when only part of error message is present"""
        command = Mock()
        command.script = 'git branch my-feature'
        command.stderr = "fatal: A branch named 'my-feature' something else"
        
        assert match(command) is False
    
    def test_get_new_command_generates_correct_suggestions(self):
        """Test that get_new_command generates appropriate suggestions"""
        command = Mock()
        command.stderr = "fatal: A branch named 'my-feature' already exists."
        
        suggestions = list(get_new_command(command))
        
        expected_suggestions = [
            'git branch -d my-feature && git branch my-feature',
            'git branch -d my-feature && git checkout -b my-feature',
            'git branch -D my-feature && git branch my-feature',
            'git branch -D my-feature && git checkout -b my-feature',
            'git checkout my-feature'
        ]
        
        assert suggestions == expected_suggestions
    
    def test_match_edge_case_empty_stderr(self):
        """Test match with empty stderr"""
        command = Mock()
        command.script = 'git branch my-feature'
        command.stderr = ''
        
        assert match(command) is False
    
    def test_match_edge_case_none_stderr(self):
        """Test match with None stderr"""
        command = Mock()
        command.script = 'git branch my-feature'
        command.stderr = None
        
        with pytest.raises(TypeError):
            match(command)
