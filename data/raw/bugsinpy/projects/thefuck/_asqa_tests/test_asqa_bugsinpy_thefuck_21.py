import pytest
from unittest.mock import Mock
from thefuck.rules.git_fix_stash import match


def test_match_with_single_word_command():
    """Test that match handles single word commands without crashing"""
    command = Mock()
    command.script = "git"
    command.stderr = "usage: git [--version] [--help]"
    
    result = match(command)
    assert result is False


def test_match_with_empty_command():
    """Test that match handles empty commands without crashing"""
    command = Mock()
    command.script = ""
    command.stderr = "usage: git [--version] [--help]"
    
    result = match(command)
    assert result is False


def test_match_with_whitespace_only_command():
    """Test that match handles whitespace-only commands without crashing"""
    command = Mock()
    command.script = "   "
    command.stderr = "usage: git [--version] [--help]"
    
    result = match(command)
    assert result is False


def test_match_with_stash_command_and_usage_error():
    """Test that match correctly identifies stash commands with usage errors"""
    command = Mock()
    command.script = "git stash invalid_option"
    command.stderr = "usage: git stash list [<options>]"
    
    result = match(command)
    assert result is True


def test_match_with_stash_command_no_usage_error():
    """Test that match returns False for stash commands without usage errors"""
    command = Mock()
    command.script = "git stash list"
    command.stderr = "stash@{0}: WIP on master: abc123 Some commit"
    
    result = match(command)
    assert result is False


def test_match_with_non_stash_command():
    """Test that match returns False for non-stash git commands"""
    command = Mock()
    command.script = "git commit -m 'test'"
    command.stderr = "usage: git commit [<options>]"
    
    result = match(command)
    assert result is False