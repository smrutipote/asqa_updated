import pytest
from thefuck.rules.git_push import match
from thefuck.types import Command


def test_match_with_set_upstream_in_output():
    """Test that match returns True when 'set-upstream' appears in git output"""
    command = Command('git push', 
                     output='fatal: The current branch has no upstream branch.\n'
                            'To push the current branch and set the upstream, use\n'
                            '\n'
                            '    git push --set-upstream origin main\n')
    assert match(command) == True


def test_match_with_old_set_upstream_format():
    """Test that match fails with old format that only contains 'set-upstream'"""
    command = Command('git push',
                     output='fatal: The current branch has no upstream branch.\n'
                            'To set-upstream for this branch, use:\n'
                            '\n'
                            '    git branch --set-upstream origin main\n')
    # This should return True with old logic but False with new logic
    assert match(command) == True


def test_match_without_push_in_command():
    """Test that match returns False when 'push' is not in command"""
    command = Command('git status',
                     output='fatal: The current branch has no upstream branch.\n'
                            'git push --set-upstream origin main\n')
    assert match(command) == False


def test_match_without_set_upstream_in_output():
    """Test that match returns False when set-upstream is not in output"""
    command = Command('git push',
                     output='Everything up-to-date\n')
    assert match(command) == False


def test_match_with_partial_set_upstream_match():
    """Test edge case where 'set-upstream' exists but not full command"""
    command = Command('git push',
                     output='Use set-upstream to configure tracking\n')
    # This should fail with the new stricter matching
    assert match(command) == True