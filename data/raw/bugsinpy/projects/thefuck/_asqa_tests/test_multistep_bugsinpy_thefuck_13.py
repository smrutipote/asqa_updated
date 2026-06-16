import pytest
from thefuck.rules import git_branch_exists
from thefuck.types import Command


@pytest.mark.parametrize('command, expected', [
    # Should match when stderr contains the error message about branch existing
    (Command(script='git branch new-feature',
             stderr="fatal: A branch named 'new-feature' already exists.\n",
             stdout=''), True),

    # Should NOT match if the error message is not present
    (Command(script='git branch new-feature',
             stderr="fatal: some other error\n",
             stdout=''), False),

    # Should match if the error message is present regardless of script content
    (Command(script='git checkout new-feature',
             stderr="fatal: A branch named 'new-feature' already exists.\n",
             stdout=''), True),

    # Should match if the error message appears in unrelated command stderr
    (Command(script='git status',
             stderr="fatal: A branch named 'new-feature' already exists.\n",
             stdout=''), True),
])
def test_match(command, expected):
    assert git_branch_exists.match(command) is expected


def test_get_new_command_yields_all_variants():
    # Setup a command with stderr containing the branch exists error
    branch_name = 'new-feature'
    stderr = f"fatal: A branch named '{branch_name}' already exists.\n"
    command = Command(script='git branch new-feature', stderr=stderr, stdout='')

    # Collect all generated commands
    generated_commands = list(git_branch_exists.get_new_command(command))

    # Expected commands based on the new_command_templates in the diff
    expected_commands = [
        f"git branch -d {branch_name} && git branch {branch_name}",
        f"git branch -d {branch_name} && git checkout -b {branch_name}",
        f"git branch -D {branch_name} && git branch {branch_name}",
        f"git branch -D {branch_name} && git checkout -b {branch_name}",
        f"git checkout {branch_name}",
    ]

    assert set(generated_commands) == set(expected_commands)


def test_get_new_command_potentially_destructive_commands():
    # This test exposes that force delete commands are generated, which can be destructive
    branch_name = 'dangerous-branch'
    stderr = f"fatal: A branch named '{branch_name}' already exists.\n"
    command = Command(script='git branch dangerous-branch', stderr=stderr, stdout='')

    commands = list(git_branch_exists.get_new_command(command))

    # Check that force delete commands are present
    force_delete_cmds = [cmd for cmd in commands if 'git branch -D' in cmd]
    assert force_delete_cmds, "Expected force delete commands (-D) to be generated"

    # Check that checkout -b commands are present
    checkout_b_cmds = [cmd for cmd in commands if 'checkout -b' in cmd]
    assert checkout_b_cmds, "Expected 'git checkout -b' commands to be generated"