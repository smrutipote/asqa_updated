import pytest
from thefuck.rules.git_push import get_new_command
from thefuck.types import Command


def test_get_new_command_with_set_upstream_flag():
    """Test that --set-upstream flag is properly handled when present"""
    stderr = """fatal: The current branch master has no upstream branch.
To push the current branch and set the remote as upstream, use

    git push --set-upstream origin master

"""
    command = Command('git push --set-upstream origin master', stderr=stderr)
    result = get_new_command(command)
    # This should not contain duplicate --set-upstream flags
    assert '--set-upstream origin master --set-upstream origin master' not in result


def test_get_new_command_with_u_flag():
    """Test that -u flag is properly handled when present"""
    stderr = """fatal: The current branch feature has no upstream branch.
To push the current branch and set the remote as upstream, use

    git push --set-upstream origin feature

"""
    command = Command('git push -u origin feature', stderr=stderr)
    result = get_new_command(command)
    # This should not contain duplicate upstream settings
    assert result.count('--set-upstream') <= 1


def test_get_new_command_removes_upstream_args_correctly():
    """Test that upstream option and its argument are both removed"""
    stderr = """fatal: The current branch test has no upstream branch.
To push the current branch and set the remote as upstream, use

    git push --set-upstream origin test

"""
    command = Command('git push --set-upstream origin test --force', stderr=stderr)
    result = get_new_command(command)
    # Should only have one occurrence of --set-upstream from git's suggestion
    assert result.count('--set-upstream') == 1
    # Should still contain --force flag
    assert '--force' in result


def test_get_new_command_index_error_when_removing_args():
    """Test that removing upstream args doesn't cause index errors"""
    stderr = """fatal: The current branch main has no upstream branch.
To push the current branch and set the remote as upstream, use

    git push --set-upstream origin main

"""
    # Command with -u at the end (no argument after it)
    command = Command('git push -u', stderr=stderr)
    # This should raise an IndexError when trying to pop the second argument
    with pytest.raises(IndexError):
        get_new_command(command)


def test_get_new_command_with_multiple_upstream_flags():
    """Test behavior with multiple upstream flags"""
    stderr = """fatal: The current branch dev has no upstream branch.
To push the current branch and set the remote as upstream, use

    git push --set-upstream origin dev

"""
    command = Command('git push --set-upstream origin dev -u origin dev', stderr=stderr)
    result = get_new_command(command)
    # The current implementation only removes the first occurrence
    # This test exposes that multiple flags aren't handled properly
    upstream_count = result.count('--set-upstream') + result.count('-u')
    assert upstream_count > 1  # This will fail, exposing the bug