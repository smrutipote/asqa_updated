import pytest
from thefuck.types import Command
from thefuck.rules import sudo


def test_match_returns_false_when_command_starts_with_sudo():
    """Test that match returns False when command already starts with sudo"""
    command = Command('sudo ls /root', 'permission denied', '')
    command.script_parts = ['sudo', 'ls', '/root']
    
    result = sudo.match(command)
    
    assert result is False


def test_match_returns_true_for_permission_denied_without_sudo():
    """Test that match returns True for permission denied when not using sudo"""
    command = Command('ls /root', 'permission denied', '')
    command.script_parts = ['ls', '/root']
    
    result = sudo.match(command)
    
    assert result is True


def test_match_returns_true_for_permission_denied_in_stdout():
    """Test that match returns True for permission denied in stdout"""
    command = Command('cat /etc/shadow', '', 'permission denied')
    command.script_parts = ['cat', '/etc/shadow']
    
    result = sudo.match(command)
    
    assert result is True


def test_match_handles_empty_script_parts():
    """Test that match handles empty script_parts without crashing"""
    command = Command('ls /root', 'permission denied', '')
    command.script_parts = []
    
    result = sudo.match(command)
    
    assert result is True


def test_match_handles_none_script_parts():
    """Test that match handles None script_parts without crashing"""
    command = Command('ls /root', 'permission denied', '')
    command.script_parts = None
    
    result = sudo.match(command)
    
    assert result is True


def test_match_case_insensitive_pattern_matching():
    """Test that pattern matching is case insensitive"""
    command = Command('ls /root', 'PERMISSION DENIED', '')
    command.script_parts = ['ls', '/root']
    
    result = sudo.match(command)
    
    assert result is True


def test_match_with_sudo_in_middle_of_command():
    """Test that match works correctly when sudo is not the first command"""
    command = Command('echo sudo ls', 'permission denied', '')
    command.script_parts = ['echo', 'sudo', 'ls']
    
    result = sudo.match(command)
    
    assert result is True