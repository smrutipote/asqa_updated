import pytest
from thefuck.rules import vagrant_up
from thefuck.types import Command
from thefuck import shells


def test_get_new_command_with_machine_returns_list():
    command = Command('vagrant status machine1', '')
    settings = {}
    
    result = vagrant_up.get_new_command(command, settings)
    
    # The bug: when machine is specified, it should return a single command string,
    # but the new code returns a list of two commands
    assert isinstance(result, str), f"Expected string but got {type(result)}: {result}"


def test_get_new_command_without_machine_returns_string():
    command = Command('vagrant status', '')
    settings = {}
    
    result = vagrant_up.get_new_command(command, settings)
    
    # This should work correctly - returns a single command when no machine specified
    assert isinstance(result, str)
    assert result == shells.and_("vagrant up", "vagrant status")


def test_get_new_command_with_short_command():
    command = Command('vagrant', '')
    settings = {}
    
    result = vagrant_up.get_new_command(command, settings)
    
    # Should return string, not list
    assert isinstance(result, str)


def test_get_new_command_machine_concatenation():
    command = Command('vagrant status web-server', '')
    settings = {}
    
    result = vagrant_up.get_new_command(command, settings)
    
    # The original code would concatenate machine name properly
    # The new code breaks this by returning a list instead of a string
    expected = shells.and_("vagrant up web-server", "vagrant status web-server")
    assert result == expected, f"Expected '{expected}' but got {result}"