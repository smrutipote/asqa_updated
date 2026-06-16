import pytest
from thefuck.rules.open import match, get_new_command
from thefuck.types import Command


def test_get_new_command_basic_case():
    command = Command('open google.com', '')
    result = get_new_command(command, {})
    assert result == 'open http://google.com'


def test_get_new_command_with_multiple_open_occurrences():
    command = Command('open open.example.com', '')
    result = get_new_command(command, {})
    # The bug: replace() will replace ALL occurrences of 'open '
    # This should be 'open http://open.example.com' but will be 'http://open http://example.com'
    assert result == 'open http://open.example.com'


def test_get_new_command_with_open_in_domain_name():
    command = Command('open myopen.com', '')
    result = get_new_command(command, {})
    # The bug: replace() will replace 'open ' in 'myopen ' 
    # This should be 'open http://myopen.com' but will be 'myhttp://myopen.com'
    assert result == 'open http://myopen.com'


def test_get_new_command_with_open_word_in_middle():
    command = Command('open site-open-test.com', '')
    result = get_new_command(command, {})
    assert result == 'open http://site-open-test.com'


def test_get_new_command_preserves_path():
    command = Command('open example.com/path', '')
    result = get_new_command(command, {})
    assert result == 'open http://example.com/path'


def test_match_function():
    # Test that match works correctly
    command = Command('open google.com', '')
    assert match(command, {}) == True
    
    command = Command('curl google.com', '')
    assert match(command, {}) == False