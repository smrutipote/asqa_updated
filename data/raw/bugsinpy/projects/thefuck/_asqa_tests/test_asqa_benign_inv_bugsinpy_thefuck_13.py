import pytest
import sys
import os

# Add the project root to Python path to find thefuck modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from thefuck.types import Command
from thefuck.rules.git_branch_exists import match, get_new_command


def test_match_requires_branch_in_script():
    """Test that match function requires 'branch' in command script"""
    # This should match - has 'branch' in script and proper error message
    command_with_branch = Command('git branch new-feature', 
                                 stderr="fatal: A branch named 'new-feature' already exists.")
    assert match(command_with_branch) == True
    
    # This should NOT match - missing 'branch' in script despite proper error
    command_without_branch = Command('git checkout -b new-feature',
                                   stderr="fatal: A branch named 'new-feature' already exists.")
    assert match(command_without_branch) == False


def test_match_false_negative_checkout_command():
    """Test that checkout -b commands are incorrectly rejected by match function"""
    # This is a valid git command that creates a branch and should be handled
    # but the new match logic incorrectly rejects it
    command = Command('git checkout -b feature-branch',
                     stderr="fatal: A branch named 'feature-branch' already exists.")
    
    # This assertion will fail, exposing the bug where valid checkout commands are rejected
    assert match(command) == True, "checkout -b commands should match when branch already exists"


def test_get_new_command_missing_checkout_templates():
    """Test that get_new_command no longer suggests checkout -b alternatives"""
    command = Command('git branch new-feature',
                     stderr="fatal: A branch named 'new-feature' already exists.")
    
    suggestions = list(get_new_command(command))
    
    # Check that checkout -b suggestions are missing (this exposes the removed functionality)
    checkout_suggestions = [s for s in suggestions if 'checkout -b' in s]
    assert len(checkout_suggestions) > 0, "Should suggest checkout -b alternatives but they were removed"


def test_match_with_partial_error_message():
    """Test match function with incomplete error message"""
    # Test with only first part of error message
    command1 = Command('git branch test',
                      stderr="fatal: A branch named 'test'")
    assert match(command1) == False
    
    # Test with only second part of error message  
    command2 = Command('git branch test',
                      stderr=" already exists.")
    assert match(command2) == False


def test_get_new_command_extracts_branch_name_correctly():
    """Test that branch name extraction works with various branch names"""
    command = Command('git branch feature/new-stuff',
                     stderr="fatal: A branch named 'feature/new-stuff' already exists.")
    
    suggestions = list(get_new_command(command))
    
    # All suggestions should contain the correct branch name
    for suggestion in suggestions:
        assert 'feature/new-stuff' in suggestion
    
    # Should have at least some suggestions
    assert len(suggestions) > 0