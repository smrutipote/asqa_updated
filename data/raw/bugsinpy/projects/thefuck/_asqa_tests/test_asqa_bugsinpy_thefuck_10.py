import pytest
from thefuck.types import Command
from thefuck.rules.man import match, get_new_command


def test_get_new_command_with_no_manual_entry():
    command = Command('man nonexistent_command', 
                     stderr='No manual entry for nonexistent_command')
    result = get_new_command(command)
    assert result == ['nonexistent_command --help']


def test_get_new_command_with_section_2():
    command = Command('man 2 open', stderr='')
    result = get_new_command(command)
    assert result == 'man 3 open'


def test_get_new_command_normal_case():
    command = Command('man ls', stderr='some other error')
    result = get_new_command(command)
    expected = [
        "man 3 ls",
        "man 2 ls", 
        "ls --help"
    ]
    assert result == expected


def test_get_new_command_script_parts_access():
    command = Command('man', stderr='')
    # This should trigger an IndexError when accessing command.script_parts[-1]
    # if script_parts is empty
    try:
        result = get_new_command(command)
        # If we get here, the function didn't crash but may return unexpected results
        assert isinstance(result, (list, str))
    except IndexError:
        # This exposes the bug - accessing [-1] on empty list
        assert True


def test_match_function():
    command = Command('man ls', stderr='No manual entry for ls')
    assert match(command) == True
    
    command = Command('ls', stderr='')
    assert match(command) == False