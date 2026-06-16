import pytest
from thefuck.rules.git_push import match, get_new_command
from thefuck.types import Command


def test_git_push_upstream_option_at_end():
    """Test git push with -u option at the end of command"""
    command = Command('git push -u', 
                     stderr='fatal: The current branch master has no upstream branch.\n'
                            'To push the current branch and set the remote as upstream, use\n'
                            '    git push --set-upstream origin master\n')
    
    assert match(command)
    result = get_new_command(command)
    assert result == 'git push --set-upstream origin master'


def test_git_push_upstream_option_with_remote():
    """Test git push with -u option followed by remote name"""
    command = Command('git push -u origin', 
                     stderr='fatal: The current branch master has no upstream branch.\n'
                            'To push the current branch and set the remote as upstream, use\n'
                            '    git push --set-upstream origin master\n')
    
    assert match(command)
    result = get_new_command(command)
    assert result == 'git push --set-upstream origin master'


def test_git_push_upstream_option_with_remote_and_branch():
    """Test git push with -u option followed by remote and branch"""
    command = Command('git push -u origin feature-branch', 
                     stderr='fatal: The current branch feature-branch has no upstream branch.\n'
                            'To push the current branch and set the remote as upstream, use\n'
                            '    git push --set-upstream origin feature-branch\n')
    
    assert match(command)
    result = get_new_command(command)
    assert result == 'git push --set-upstream origin feature-branch'


def test_git_push_set_upstream_option_at_end():
    """Test git push with --set-upstream option at the end"""
    command = Command('git push --set-upstream', 
                     stderr='fatal: The current branch master has no upstream branch.\n'
                            'To push the current branch and set the remote as upstream, use\n'
                            '    git push --set-upstream origin master\n')
    
    assert match(command)
    result = get_new_command(command)
    assert result == 'git push --set-upstream origin master'


def test_git_push_no_upstream_options():
    """Test git push without any upstream options"""
    command = Command('git push', 
                     stderr='fatal: The current branch master has no upstream branch.\n'
                            'To push the current branch and set the remote as upstream, use\n'
                            '    git push --set-upstream origin master\n')
    
    assert match(command)
    result = get_new_command(command)
    assert result == 'git push --set-upstream origin master'