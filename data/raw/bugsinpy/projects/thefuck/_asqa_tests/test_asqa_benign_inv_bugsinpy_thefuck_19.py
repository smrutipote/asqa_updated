import pytest
import sys
import os

# Add the thefuck package to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from thefuck.rules.git_push_force import get_new_command, match
from thefuck.types import Command


def test_get_new_command_uses_force_instead_of_force_with_lease():
    """Test that get_new_command replaces 'push' with 'push --force' instead of safer 'push --force-with-lease'"""
    command = Command('git push origin main', '')
    result = get_new_command(command)
    
    # This test will fail if the code correctly uses --force-with-lease (safer option)
    # but will pass with the buggy --force implementation
    assert result == 'git push --force origin main'
    
    # The bug is that it should use --force-with-lease for safety
    # This assertion will expose the dangerous behavior
    assert '--force-with-lease' not in result
    assert '--force' in result


def test_get_new_command_with_complex_git_push():
    """Test get_new_command with more complex git push command"""
    command = Command('git push -u origin feature-branch', '')
    result = get_new_command(command)
    
    # Verify it uses the dangerous --force instead of safer --force-with-lease
    assert result == 'git push --force -u origin feature-branch'
    assert '--force-with-lease' not in result


def test_get_new_command_preserves_other_arguments():
    """Test that other git push arguments are preserved when adding force"""
    command = Command('git push --set-upstream origin develop', '')
    result = get_new_command(command)
    
    # Should preserve other arguments but use dangerous --force
    assert '--set-upstream' in result
    assert 'origin develop' in result
    assert result == 'git push --force --set-upstream origin develop'
    
    # This exposes the bug - it should use --force-with-lease for safety
    assert '--force-with-lease' not in result


def test_match_function_identifies_push_rejection():
    """Test that match function correctly identifies when git push was rejected"""
    # Test command that should match (typical push rejection)
    rejected_command = Command('git push origin main', 
                              'To github.com:user/repo.git\n ! [rejected] main -> main (non-fast-forward)')
    assert match(rejected_command) is True
    
    # Test command that should not match
    successful_command = Command('git push origin main', 'Everything up-to-date')
    assert match(successful_command) is False


def test_dangerous_force_behavior_exposed():
    """Test that exposes the dangerous behavior of using --force instead of --force-with-lease"""
    command = Command('git push', '')
    result = get_new_command(command)
    
    # This test specifically checks for the dangerous behavior
    # --force can overwrite others' work without checking
    # --force-with-lease is safer as it checks if remote has changed
    assert result == 'git push --force'
    
    # The bug: using --force is dangerous and can cause data loss
    # The safe version should be 'git push --force-with-lease'
    expected_safe_command = 'git push --force-with-lease'
    assert result != expected_safe_command, f"Command uses dangerous --force instead of safer --force-with-lease"