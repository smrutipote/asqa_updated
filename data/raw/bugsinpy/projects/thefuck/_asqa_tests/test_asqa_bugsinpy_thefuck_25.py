import pytest
from thefuck.rules.mkdir_p import match, get_new_command
from thefuck.types import Command


def test_get_new_command_with_mkdir_at_start():
    command = Command('mkdir test_dir', '')
    result = get_new_command(command, {})
    assert result == 'mkdir -p test_dir'


def test_get_new_command_with_mkdir_in_middle():
    command = Command('echo mkdir test', '')
    result = get_new_command(command, {})
    # This should NOT be transformed since mkdir is not a command here
    assert result == 'echo mkdir test'


def test_get_new_command_with_mkdir_as_part_of_word():
    command = Command('makedir test', '')
    result = get_new_command(command, {})
    # This should NOT be transformed since it's "makedir" not "mkdir"
    assert result == 'makedir test'


def test_get_new_command_with_mkdir_after_pipe():
    command = Command('ls | mkdir test', '')
    result = get_new_command(command, {})
    # This should transform the mkdir part
    assert result == 'ls | mkdir -p test'


def test_get_new_command_with_mkdir_after_semicolon():
    command = Command('cd /tmp; mkdir test', '')
    result = get_new_command(command, {})
    # This should transform the mkdir part
    assert result == 'cd /tmp; mkdir -p test'


def test_get_new_command_with_mkdir_substring():
    command = Command('somemkdir test', '')
    result = get_new_command(command, {})
    # This should NOT be transformed since mkdir is part of another word
    assert result == 'somemkdir test'