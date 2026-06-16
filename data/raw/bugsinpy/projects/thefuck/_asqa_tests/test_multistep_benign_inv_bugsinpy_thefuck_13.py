import re
import pytest
from types import SimpleNamespace

import thefuck.rules.git_branch_exists as git_branch_exists
from thefuck.types import Command


class DummyShell:
    def and_(self, *commands):
        return ' && '.join(commands)


shell = DummyShell()


@pytest.mark.parametrize('script,stderr,expected', [
    # Should match only if 'branch' in script and stderr contains the exact error message
    ("git branch new-feature", "fatal: A branch named 'new-feature' already exists.", True),
    ("git checkout -b new-feature", "fatal: A branch named 'new-feature' already exists.", False),
    ("git branch new-feature", "fatal: some other error", False),
    ("git branch new-feature", "", False),
    ("git checkout new-feature", "fatal: A branch named 'new-feature' already exists.", False),
])
def test_match(script, stderr, expected):
    command = SimpleNamespace(script=script, stderr=stderr)
    assert git_branch_exists.match(command) is expected


def test_get_new_command_yields_expected_commands():
    # The stderr contains the branch name 'feature1'
    branch_name = 'feature1'
    stderr = f"fatal: A branch named '{branch_name}' already exists."
    command = SimpleNamespace(stderr=stderr)

    # Collect all generated commands
    generated_commands = list(git_branch_exists.get_new_command(command))

    # Expected commands after refactor (without checkout -b variants)
    expected_commands = [
        f"git branch -d {branch_name} && git branch {branch_name}",
        f"git branch -D {branch_name} && git branch {branch_name}",
        f"git checkout {branch_name}",
    ]

    assert generated_commands == expected_commands


def test_get_new_command_with_unexpected_stderr_format():
    # If stderr does not match the regex, get_new_command should raise IndexError
    command = SimpleNamespace(stderr="fatal: branch already exists")
    with pytest.raises(IndexError):
        list(git_branch_exists.get_new_command(command))


def test_get_new_command_with_malicious_stderr():
    # Simulate stderr with unexpected content that could break regex
    malicious_branch = "branch'; rm -rf / #"
    stderr = f"fatal: A branch named '{malicious_branch}' already exists."
    command = SimpleNamespace(stderr=stderr)

    # The regex will extract the malicious branch name as is
    generated_commands = list(git_branch_exists.get_new_command(command))

    expected_commands = [
        f"git branch -d {malicious_branch} && git branch {malicious_branch}",
        f"git branch -D {malicious_branch} && git branch {malicious_branch}",
        f"git checkout {malicious_branch}",
    ]

    assert generated_commands == expected_commands


def test_match_false_positive_with_similar_stderr():
    # stderr contains similar but not exact error message
    stderr = "fatal: A branch named 'feature' does not exist."
    command = SimpleNamespace(script="git branch feature", stderr=stderr)
    assert not git_branch_exists.match(command)