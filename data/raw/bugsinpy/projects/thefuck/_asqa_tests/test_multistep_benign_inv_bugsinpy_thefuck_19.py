import pytest
from thefuck.rules.git_push_force import get_new_command

class Command:
    def __init__(self, script):
        self.script = script

def test_get_new_command_replaces_push_with_force():
    # Original command with 'git push'
    cmd = Command('git push origin master')
    new_cmd = get_new_command(cmd)
    # The new command should replace 'push' with 'push --force'
    assert 'push --force' in new_cmd
    assert 'push --force-with-lease' not in new_cmd
    # The rest of the command should remain unchanged
    assert 'origin master' in new_cmd

def test_get_new_command_only_replaces_first_push():
    # Command with multiple 'push' occurrences
    cmd = Command('git push origin master && git push upstream develop')
    new_cmd = get_new_command(cmd)
    # Only the first 'push' should be replaced with 'push --force'
    assert new_cmd.count('push --force') == 1
    # The second 'push' should remain unchanged
    assert 'git push upstream develop' in new_cmd

def test_get_new_command_does_not_modify_non_push_commands():
    # Command without 'push'
    cmd = Command('git pull origin master')
    new_cmd = get_new_command(cmd)
    # The command should remain unchanged
    assert new_cmd == cmd.script

def test_get_new_command_replaces_exact_push_word():
    # Command where 'push' is part of another word
    cmd = Command('git pushy origin master')
    new_cmd = get_new_command(cmd)
    # 'pushy' should not be replaced
    assert 'pushy' in new_cmd
    # Since 'push' is not present as a separate word, no replacement should occur
    assert new_cmd == cmd.script