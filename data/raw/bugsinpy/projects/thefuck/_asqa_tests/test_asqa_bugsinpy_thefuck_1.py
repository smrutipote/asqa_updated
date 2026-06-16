import pytest
from thefuck.rules.pip_unknown_command import match, get_new_command
from thefuck.types import Command


def test_match_with_unknown_command_error():
    command = Command('pip instal numpy', 'ERROR: unknown command "instal"\n\nDid you mean one of:\n    install\n    uninstall')
    assert match(command) is True


def test_match_with_no_error():
    command = Command('pip install numpy', 'Successfully installed numpy-1.21.0')
    assert match(command) is False


def test_get_new_command_with_hyphenated_commands():
    command = Command('pip show-files numpy', 'ERROR: unknown command "show-files"\n\nmaybe you meant "show"')
    result = get_new_command(command)
    assert result == 'pip show numpy'


def test_get_new_command_with_underscored_commands():
    command = Command('pip freeze_local', 'ERROR: unknown command "freeze_local"\n\nmaybe you meant "freeze"')
    result = get_new_command(command)
    assert result == 'pip freeze'


def test_get_new_command_with_numbers_in_command():
    command = Command('pip install2 numpy', 'ERROR: unknown command "install2"\n\nmaybe you meant "install"')
    result = get_new_command(command)
    assert result == 'pip install numpy'


def test_get_new_command_with_special_characters():
    command = Command('pip list@all', 'ERROR: unknown command "list@all"\n\nmaybe you meant "list"')
    result = get_new_command(command)
    assert result == 'pip list'


def test_get_new_command_basic_typo():
    command = Command('pip instal numpy', 'ERROR: unknown command "instal"\n\nmaybe you meant "install"')
    result = get_new_command(command)
    assert result == 'pip install numpy'