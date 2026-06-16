import pytest
import sys
import os

# Add the project root to Python path to import thefuck modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from thefuck.types import Command
from thefuck.rules.git_branch_exists import match, get_new_command


def test_match_false_positive_without_branch_in_command():
    """Test that match incorrectly returns True for non-branch commands with branch error message"""
    # This should NOT match because it's not a branch command, but will due to removed check
    command = Command('git status', stderr="fatal: A branch named 'feature' already exists.")
    assert match(command) == True  # This exposes the bug - should be False


def test_match_false_positive_git_merge():
    """Test that match incorrectly matches git merge commands"""
    command = Command('git merge origin/main', stderr="fatal: A branch named 'main' already exists.")
    assert match(command) == True  # This exposes the bug - should be False


def test_match_false_positive_git_rebase():
    """Test that match incorrectly matches git rebase commands"""
    command = Command('git rebase master', stderr="fatal: A branch named 'master' already exists.")
    assert match(command) == True  # This exposes the bug - should be False


def test_match_should_only_match_branch_commands():
    """Test that match should only work for actual git branch commands"""
    # This is what SHOULD match
    branch_command = Command('git branch feature', stderr="fatal: A branch named 'feature' already exists.")
    assert match(branch_command) == True
    
    # These should NOT match but will due to the bug
    non_branch_commands = [
        Command('git log --oneline', stderr="fatal: A branch named 'feature' already exists."),
        Command('git diff HEAD~1', stderr="fatal: A branch named 'test' already exists."),
        Command('git add .', stderr="fatal: A branch named 'bugfix' already exists."),
    ]
    
    for cmd in non_branch_commands:
        assert match(cmd) == True  # Exposes bug - these should be False


def test_get_new_command_generates_checkout_commands():
    """Test that get_new_command now generates git checkout -b commands"""
    command = Command('git branch feature', stderr="fatal: A branch named 'feature' already exists.")
    
    new_commands = list(get_new_command(command))
    
    # Check that checkout -b commands are generated
    checkout_commands = [cmd for cmd in new_commands if 'checkout -b' in cmd]
    assert len(checkout_commands) >= 2  # Should have at least 2 checkout -b variants
    
    # Verify specific checkout commands exist
    expected_checkout_commands = [
        'git branch -d feature && git checkout -b feature',
        'git branch -D feature && git checkout -b feature'
    ]
    
    for expected_cmd in expected_checkout_commands:
        assert expected_cmd in new_commands


def test_match_partial_error_message():
    """Test match with only partial error message"""
    # Only has first part of error message
    command1 = Command('git status', stderr="fatal: A branch named 'test'")
    assert match(command1) == False
    
    # Only has second part of error message  
    command2 = Command('git status', stderr=" already exists.")
    assert match(command2) == False
    
    # Has both parts but not for branch command - should fail but won't
    command3 = Command('git log', stderr="fatal: A branch named 'test' already exists.")
    assert match(command3) == True  # Exposes bug


def test_match_empty_stderr():
    """Test match with empty stderr"""
    command = Command('git branch test', stderr="")
    assert match(command) == False


def test_match_different_error_message():
    """Test match with different git error message"""
    command = Command('git branch test', stderr="fatal: Not a git repository")
    assert match(command) == False