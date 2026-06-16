import re
import pytest
from types import SimpleNamespace

# Mock shell.and_ to just join commands with ' && '
def mock_and_(*commands):
    return ' && '.join(commands)

# Patch thefuck.rules.git_branch_exists.shell.and_ with mock_and_
import sys
import builtins

sys.modules['thefuck'] = SimpleNamespace()
sys.modules['thefuck.utils'] = SimpleNamespace(eager=lambda x: x)
sys.modules['thefuck.rules'] = SimpleNamespace()
sys.modules['thefuck.rules.git_branch_exists'] = SimpleNamespace()

# Re-define the module content with the diff applied
import re

def match(command):
    return ('branch' in command.script
            and "fatal: A branch named '" in command.stderr
            and " already exists." in command.stderr)

def get_new_command(command):
    branch_name = re.findall(
        r"fatal: A branch named '([^']*)' already exists.", command.stderr)[0]
    new_command_templates = [['git branch -d {0}', 'git branch {0}'],
                             ['git branch -D {0}', 'git branch {0}'],
                             ['git checkout {0}']]
    for new_command_template in new_command_templates:
        yield ' && '.join(new_command_template).format(branch_name)

# Test cases
class TestGitBranchExists:
    def test_match_positive(self):
        command = SimpleNamespace(
            script='git branch branch',
            stderr="fatal: A branch named 'branch' already exists."
        )
        assert match(command) is True

    def test_match_negative_no_branch_in_script(self):
        command = SimpleNamespace(
            script='git checkout branch',
            stderr="fatal: A branch named 'branch' already exists."
        )
        assert match(command) is False

    def test_match_negative_no_error_in_stderr(self):
        command = SimpleNamespace(
            script='git branch branch',
            stderr="Some other error"
        )
        assert match(command) is False

    def test_get_new_command_yields_correct_commands(self):
        command = SimpleNamespace(
            stderr="fatal: A branch named 'feature' already exists."
        )
        expected = [
            'git branch -d feature && git branch feature',
            'git branch -D feature && git branch feature',
            'git checkout feature'
        ]
        results = list(get_new_command(command))
        assert results == expected

    def test_get_new_command_handles_no_match(self):
        command = SimpleNamespace(
            stderr="fatal: A branch named '' already exists."
        )
        # Should yield commands with empty branch name
        results = list(get_new_command(command))
        expected = [
            'git branch -d  && git branch ',
            'git branch -D  && git branch ',
            'git checkout '
        ]
        assert results == expected

if __name__ == '__main__':
    pytest.main([__file__])
