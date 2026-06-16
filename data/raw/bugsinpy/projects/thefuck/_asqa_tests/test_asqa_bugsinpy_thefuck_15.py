import pytest
from unittest.mock import Mock
from thefuck.rules import git_add


def test_match_with_only_pathspec_error():
    """Test that match returns True when only pathspec error is present"""
    command = Mock()
    command.stderr = "error: pathspec 'nonexistent.txt' did not match any file(s) known to git."
    
    result = git_add.match(command)
    assert result is True


def test_match_with_pathspec_error_and_git_add_suggestion():
    """Test that match returns True when both pathspec error and git add suggestion are present"""
    command = Mock()
    command.stderr = "error: pathspec 'nonexistent.txt' did not match any file(s) known to git.\nDid you forget to 'git add'?"
    
    result = git_add.match(command)
    assert result is True


def test_match_with_only_git_add_suggestion():
    """Test that match returns False when only git add suggestion is present without pathspec error"""
    command = Mock()
    command.stderr = "Did you forget to 'git add'?"
    
    result = git_add.match(command)
    assert result is False


def test_match_with_unrelated_error():
    """Test that match returns False for unrelated git errors"""
    command = Mock()
    command.stderr = "fatal: not a git repository"
    
    result = git_add.match(command)
    assert result is False


def test_get_new_command_extracts_filename():
    """Test that get_new_command correctly extracts filename from stderr"""
    command = Mock()
    command.stderr = "error: pathspec 'missing_file.txt' did not match any file(s) known to git."
    command.script = "git commit -m 'test'"
    
    result = git_add.get_new_command(command)
    expected = "git add -- missing_file.txt && git commit -m 'test'"
    assert result == expected


def test_get_new_command_with_special_characters():
    """Test that get_new_command handles filenames with special characters"""
    command = Mock()
    command.stderr = "error: pathspec 'file with spaces.txt' did not match any file(s) known to git."
    command.script = "git status"
    
    result = git_add.get_new_command(command)
    expected = "git add -- file with spaces.txt && git status"
    assert result == expected


def test_get_new_command_fails_with_no_pathspec_match():
    """Test that get_new_command raises IndexError when no pathspec pattern is found"""
    command = Mock()
    command.stderr = "some other git error message"
    command.script = "git commit"
    
    with pytest.raises(IndexError):
        git_add.get_new_command(command)