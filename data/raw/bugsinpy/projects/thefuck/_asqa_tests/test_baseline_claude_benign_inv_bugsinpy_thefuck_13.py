import pytest
from unittest.mock import Mock
from thefuck.rules.git_branch_exists import match, get_new_command


class TestGitBranchExists:
    def test_match_with_branch_and_fatal_error(self):
        """Test that match returns True when 'branch' is in script and fatal error is present"""
        command = Mock()
        command.script = 'git branch feature-branch'
        command.stderr = "fatal: A branch named 'feature-branch' already exists."
        
        assert match(command) is True
    
    def test_match_without_branch_in_script(self):
        """Test that match returns False when 'branch' is not in script"""
        command = Mock()
        command.script = 'git checkout feature-branch'
        command.stderr = "fatal: A branch named 'feature-branch' already exists."
        
        assert match(command) is False
    
    def test_match_without_fatal_error(self):
        """Test that match returns False when fatal error is not present"""
        command = Mock()
        command.script = 'git branch feature-branch'
        command.stderr = "Some other error message"
        
        assert match(command) is False
    
    def test_match_with_partial_fatal_error(self):
        """Test that match returns False when only part of fatal error is present"""
        command = Mock()
        command.script = 'git branch feature-branch'
        command.stderr = "fatal: A branch named 'feature-branch' but no already exists."
        
        assert match(command) is False
    
    def test_match_original_behavior(self):
        """Test that the original behavior still works for git checkout -b"""
        command = Mock()
        command.script = 'git checkout -b feature-branch'
        command.stderr = "fatal: A branch named 'feature-branch' already exists."
        
        # This should return False with the new logic since 'branch' is not in script
        # but 'checkout -b' contains 'branch' as substring
        result = match(command)
        # The new implementation would return True because 'branch' is in 'checkout -b feature-branch'
        assert result is True
    
    def test_get_new_command_generates_correct_suggestions(self):
        """Test that get_new_command generates the expected command suggestions"""
        command = Mock()
        command.stderr = "fatal: A branch named 'feature-branch' already exists."
        
        suggestions = list(get_new_command(command))
        
        expected_suggestions = [
            'git branch -d feature-branch && git branch feature-branch',
            'git branch -D feature-branch && git branch feature-branch', 
            'git checkout feature-branch'
        ]
        
        assert suggestions == expected_suggestions
    
    def test_get_new_command_with_special_characters(self):
        """Test get_new_command with branch names containing special characters"""
        command = Mock()
        command.stderr = "fatal: A branch named 'feature/test-branch' already exists."
        
        suggestions = list(get_new_command(command))
        
        expected_suggestions = [
            'git branch -d feature/test-branch && git branch feature/test-branch',
            'git branch -D feature/test-branch && git branch feature/test-branch',
            'git checkout feature/test-branch'
        ]
        
        assert suggestions == expected_suggestions