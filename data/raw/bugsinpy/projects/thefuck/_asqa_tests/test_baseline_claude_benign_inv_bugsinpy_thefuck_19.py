import pytest
from thefuck.rules.git_push_force import match, get_new_command
from thefuck.types import Command


class TestGitPushForce:
    def test_match_git_push_rejected(self):
        """Test that the rule matches when git push is rejected."""
        command = Command('git push origin main', 
                         stderr='! [rejected]        main -> main (non-fast-forward)\n'
                               'error: failed to push some refs to \'origin\'\n'
                               'hint: Updates were rejected because the tip of your current branch is behind')
        assert match(command) is True

    def test_match_git_push_rejected_fetch_first(self):
        """Test that the rule matches when git push suggests fetch first."""
        command = Command('git push', 
                         stderr='To https://github.com/user/repo.git\n'
                               '! [rejected]        main -> main (fetch first)\n'
                               'error: failed to push some refs')
        assert match(command) is True

    def test_match_git_push_success(self):
        """Test that the rule does not match when git push succeeds."""
        command = Command('git push origin main', 
                         stdout='Enumerating objects: 3, done.\n'
                               'Counting objects: 100% (3/3), done.')
        assert match(command) is False

    def test_match_non_git_command(self):
        """Test that the rule does not match non-git commands."""
        command = Command('ls -la', stderr='some error')
        assert match(command) is False

    def test_get_new_command_basic_push(self):
        """Test that get_new_command adds --force flag to basic git push."""
        command = Command('git push', stderr='rejected')
        result = get_new_command(command)
        assert result == 'git push --force'

    def test_get_new_command_push_with_remote_and_branch(self):
        """Test that get_new_command adds --force flag to push with remote and branch."""
        command = Command('git push origin main', stderr='rejected')
        result = get_new_command(command)
        assert result == 'git push --force origin main'

    def test_get_new_command_push_with_options(self):
        """Test that get_new_command adds --force flag to push with existing options."""
        command = Command('git push -u origin main', stderr='rejected')
        result = get_new_command(command)
        assert result == 'git push --force -u origin main'

    def test_get_new_command_preserves_other_arguments(self):
        """Test that get_new_command preserves all other arguments when adding --force."""
        command = Command('git push --set-upstream origin feature-branch', stderr='rejected')
        result = get_new_command(command)
        assert result == 'git push --force --set-upstream origin feature-branch'

    def test_force_vs_force_with_lease_safety(self):
        """Test demonstrating the safety difference between --force and --force-with-lease."""
        # This test documents the behavioral difference
        command = Command('git push origin main', stderr='rejected')
        result = get_new_command(command)
        
        # The current implementation uses --force (dangerous)
        assert '--force' in result
        assert '--force-with-lease' not in result
        
        # This demonstrates the safety issue:
        # --force will overwrite any commits on the remote branch
        # --force-with-lease will only push if the remote hasn't changed since last fetch
        # The latter is much safer for collaborative development

    def test_multiple_push_commands_in_script(self):
        """Test edge case with multiple push commands in one script."""
        command = Command('git add . && git push origin main', stderr='rejected')
        result = get_new_command(command)
        assert result == 'git add . && git push --force origin main'

    def test_push_command_case_sensitivity(self):
        """Test that the replacement is case sensitive."""
        command = Command('git PUSH origin main', stderr='rejected')
        result = get_new_command(command)
        # Should not match uppercase PUSH
        assert result == 'git PUSH origin main'  # No change expected

    def test_push_as_substring(self):
        """Test that 'push' as substring doesn't get replaced incorrectly."""
        command = Command('git pushup origin main', stderr='rejected')
        result = get_new_command(command)
        # Should not replace 'push' within 'pushup'
        assert result == 'git pushup origin main'  # No change expected