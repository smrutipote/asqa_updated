import pytest
import sys
import os

# Add the project root to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from thefuck.rules.git_push_force import get_new_command
from thefuck.types import Command


def test_get_new_command_uses_force_with_lease():
    """Test that get_new_command replaces push with push --force-with-lease"""
    command = Command('git push origin main', '')
    result = get_new_command(command)
    assert result == 'git push --force-with-lease origin main'


def test_get_new_command_preserves_other_arguments():
    """Test that other git push arguments are preserved"""
    command = Command('git push -u origin feature-branch', '')
    result = get_new_command(command)
    assert result == 'git push --force-with-lease -u origin feature-branch'


def test_get_new_command_handles_multiple_push_occurrences():
    """Test behavior when 'push' appears multiple times in command"""
    command = Command('git push origin push-branch', '')
    result = get_new_command(command)
    # This test exposes the bug: replace_argument might replace ALL occurrences
    # Expected: only the first 'push' (the git command) should be replaced
    assert result == 'git push --force-with-lease origin push-branch'


def test_get_new_command_with_existing_force_flag():
    """Test that existing --force flag is handled correctly"""
    command = Command('git push --force origin main', '')
    result = get_new_command(command)
    # This exposes potential bug: what happens if --force already exists?
    # The replacement might create 'git push --force-with-lease --force origin main'
    assert '--force --force-with-lease' not in result
    assert result == 'git push --force-with-lease origin main'


def test_get_new_command_with_existing_force_with_lease():
    """Test behavior when --force-with-lease already exists"""
    command = Command('git push --force-with-lease origin main', '')
    result = get_new_command(command)
    # This could expose a bug where the replacement creates duplicate flags
    assert result.count('--force-with-lease') == 1
    assert result == 'git push --force-with-lease origin main'