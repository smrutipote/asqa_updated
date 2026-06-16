import re
import pytest
from unittest.mock import MagicMock

# Mock shell.and_ to just join commands with ' && '
def mock_and_(*commands):
    return ' && '.join(commands)

# The code under test, simplified and adapted for testing
class Command:
    def __init__(self, script, stderr):
        self.script = script
        self.stderr = stderr

# The functions from the diff

def match(command):
    return ("fatal: A branch named '" in command.stderr
            and " already exists." in command.stderr)


def get_new_command(command):
    branch_name = re.findall(
        r"fatal: A branch named '([^']*)' already exists.", command.stderr)[0]
    new_command_templates = [['git branch -d {0}', 'git branch {0}'],
                             ['git branch -d {0}', 'git checkout -b {0}'],
                             ['git branch -D {0}', 'git branch {0}'],
                             ['git branch -D {0}', 'git checkout -b {0}'],
                             ['git checkout {0}']]
    for new_command_template in new_command_templates:
        yield mock_and_(*new_command_template).format(branch_name)


def test_match_positive():
    stderr = "fatal: A branch named 'feature' already exists."
    command = Command(script='git branch feature', stderr=stderr)
    assert match(command) is True


def test_match_negative():
    stderr = "fatal: some other error"
    command = Command(script='git branch feature', stderr=stderr)
    assert match(command) is False


def test_get_new_command_yields_correct_commands():
    stderr = "fatal: A branch named 'feature' already exists."
    command = Command(script='git branch feature', stderr=stderr)
    expected_commands = [
        'git branch -d feature && git branch feature',
        'git branch -d feature && git checkout -b feature',
        'git branch -D feature && git branch feature',
        'git branch -D feature && git checkout -b feature',
        'git checkout feature'
    ]
    results = list(get_new_command(command))
    assert results == expected_commands


def test_get_new_command_branch_name_extraction():
    stderr = "fatal: A branch named 'bugfix/123' already exists."
    command = Command(script='git branch bugfix/123', stderr=stderr)
    results = list(get_new_command(command))
    # Check that branch name is correctly extracted and used
    for cmd in results:
        assert 'bugfix/123' in cmd


if __name__ == '__main__':
    pytest.main([__file__])
