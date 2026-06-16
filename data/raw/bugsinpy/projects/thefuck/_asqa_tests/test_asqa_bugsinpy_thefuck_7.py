import pytest
from thefuck.types import Command
from thefuck.rules.php_s import match, get_new_command


def test_match_with_php_s_flag():
    command = Command('php -s localhost:8000', '')
    assert match(command) == True


def test_match_with_s_flag_in_other_context():
    command = Command('some-other-command -s argument', '')
    assert match(command) == False


def test_match_with_s_in_filename():
    command = Command('php script.php', '')
    assert match(command) == False


def test_match_with_s_in_string_literal():
    command = Command('php -e "echo \'-s\'"', '')
    assert match(command) == False


def test_match_with_dash_s_in_middle_of_word():
    command = Command('php --some-s-option', '')
    assert match(command) == False


def test_get_new_command_replaces_s_with_S():
    command = Command('php -s localhost:8000', '')
    result = get_new_command(command)
    assert result == 'php -S localhost:8000'


def test_get_new_command_with_multiple_s_flags():
    command = Command('php -s localhost:8000 -s', '')
    result = get_new_command(command)
    assert result == 'php -S localhost:8000 -S'