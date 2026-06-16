import pytest
from thefuck.rules import git_diff_staged
from thefuck.types import Command


def test_get_new_command_basic_git_diff():
    command = Command('git diff', '')
    result = git_diff_staged.get_new_command(command, {})
    assert result == 'git diff --staged'


def test_get_new_command_with_options():
    command = Command('git diff --name-only', '')
    result = git_diff_staged.get_new_command(command, {})
    assert result == 'git diff --staged --name-only'


def test_get_new_command_multiple_diff_occurrences():
    command = Command('git diff HEAD~1 diff-file.txt', '')
    result = git_diff_staged.get_new_command(command, {})
    # This should fail with the buggy implementation
    # The bug replaces ALL occurrences of ' diff' with ' diff --staged'
    # So 'git diff HEAD~1 diff-file.txt' becomes 'git diff --staged HEAD~1 diff --staged-file.txt'
    assert result == 'git diff --staged HEAD~1 diff-file.txt'


def test_get_new_command_diff_in_filename():
    command = Command('git diff my-diff-branch', '')
    result = git_diff_staged.get_new_command(command, {})
    # This should fail - the buggy code will replace ' diff' in the branch name
    assert result == 'git diff --staged my-diff-branch'


def test_get_new_command_diff_at_end():
    command = Command('git diff', '')
    result = git_diff_staged.get_new_command(command, {})
    assert result == 'git diff --staged'


def test_match_function():
    # Test the match function works correctly
    command = Command('git diff', 'fatal: bad flag \'--staged\' used after filename')
    assert git_diff_staged.match(command, {}) == True
    
    command = Command('git status', '')
    assert git_diff_staged.match(command, {}) == False