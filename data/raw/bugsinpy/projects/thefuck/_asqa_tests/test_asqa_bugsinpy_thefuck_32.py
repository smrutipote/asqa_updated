import pytest
import sys
import os

# Add the project root to the path to import the module
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from thefuck.rules.ls_lah import match


class MockCommand:
    def __init__(self, script):
        self.script = script


def test_match_ls_only():
    command = MockCommand('ls')
    assert match(command, {}) == True


def test_match_ls_with_space():
    command = MockCommand('ls file.txt')
    assert match(command, {}) == True


def test_match_ls_with_dash_should_not_match():
    command = MockCommand('ls -l')
    assert match(command, {}) == False


def test_match_ls_with_dash_and_args_should_not_match():
    command = MockCommand('ls -la file.txt')
    assert match(command, {}) == False


def test_match_command_containing_ls_but_not_starting():
    command = MockCommand('echo ls')
    assert match(command, {}) == False


def test_match_lsblk_should_not_match():
    command = MockCommand('lsblk')
    assert match(command, {}) == False


def test_match_precedence_bug_ls_space_with_dash():
    command = MockCommand('ls file ls -l')
    # This exposes the precedence bug: the condition evaluates as:
    # (command.script == 'ls' or command.script.startswith('ls ')) and not ('ls -' in command.script)
    # Due to operator precedence, this becomes:
    # command.script == 'ls' or (command.script.startswith('ls ') and not ('ls -' in command.script))
    # So even though 'ls -' is in the script, it should return True because of the first condition
    # But the intended logic would return False
    assert match(command, {}) == True


def test_match_ls_space_followed_by_dash_command():
    command = MockCommand('ls somefile ls -l')
    # This should expose the precedence issue where the logic doesn't work as intended
    assert match(command, {}) == True