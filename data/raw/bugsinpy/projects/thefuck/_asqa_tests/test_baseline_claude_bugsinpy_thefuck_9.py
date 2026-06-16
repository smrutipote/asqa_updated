import pytest
from unittest.mock import Mock
from thefuck.rules.git_push import get_new_command


class TestGitPushRule:
    def test_git_push_with_upstream_flag_and_branch(self):
        """Test normal case with -u flag and branch name"""
        command = Mock()
        command.script_parts = ['git', 'push', '-u', 'origin', 'main']
        command.stderr = (
            "fatal: The current branch main has no upstream branch.\n"
            "To push the current branch and set the remote as upstream, use\n"
            "\n"
            "    git push --set-upstream origin main\n"
            "\n"
        )
        
        result = get_new_command(command)
        assert 'push --set-upstream origin main' in result
    
    def test_git_push_with_upstream_flag_only(self):
        """Test edge case with only -u flag (no branch specified)"""
        command = Mock()
        command.script_parts = ['git', 'push', '-u']
        command.stderr = (
            "fatal: The current branch main has no upstream branch.\n"
            "To push the current branch and set the remote as upstream, use\n"
            "\n"
            "    git push --set-upstream origin main\n"
            "\n"
        )
        
        # This should not raise an IndexError
        result = get_new_command(command)
        assert 'push --set-upstream origin main' in result
    
    def test_git_push_with_set_upstream_flag_and_branch(self):
        """Test normal case with --set-upstream flag and branch name"""
        command = Mock()
        command.script_parts = ['git', 'push', '--set-upstream', 'origin', 'main']
        command.stderr = (
            "fatal: The current branch main has no upstream branch.\n"
            "To push the current branch and set the remote as upstream, use\n"
            "\n"
            "    git push --set-upstream origin main\n"
            "\n"
        )
        
        result = get_new_command(command)
        assert 'push --set-upstream origin main' in result
    
    def test_git_push_with_set_upstream_flag_only(self):
        """Test edge case with only --set-upstream flag (no branch specified)"""
        command = Mock()
        command.script_parts = ['git', 'push', '--set-upstream']
        command.stderr = (
            "fatal: The current branch main has no upstream branch.\n"
            "To push the current branch and set the remote as upstream, use\n"
            "\n"
            "    git push --set-upstream origin main\n"
            "\n"
        )
        
        # This should not raise an IndexError
        result = get_new_command(command)
        assert 'push --set-upstream origin main' in result
    
    def test_git_push_without_upstream_flags(self):
        """Test case without upstream flags"""
        command = Mock()
        command.script_parts = ['git', 'push', 'origin', 'main']
        command.stderr = (
            "fatal: The current branch main has no upstream branch.\n"
            "To push the current branch and set the remote as upstream, use\n"
            "\n"
            "    git push --set-upstream origin main\n"
            "\n"
        )
        
        result = get_new_command(command)
        assert 'push --set-upstream origin main' in result


if __name__ == '__main__':
    pytest.main([__file__])