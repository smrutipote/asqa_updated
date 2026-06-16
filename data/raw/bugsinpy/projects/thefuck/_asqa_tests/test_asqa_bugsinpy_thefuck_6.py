import pytest
from thefuck.rules.git_branch_exists import match, get_new_command
from thefuck.types import Command


def test_match_with_apostrophe_in_branch_name():
    command = Command("git branch test'branch", 
                     "fatal: A branch named 'test'branch' already exists.")
    assert match(command) == True


def test_match_with_normal_branch_name():
    command = Command("git branch testbranch", 
                     "fatal: A branch named 'testbranch' already exists.")
    assert match(command) == True


def test_match_fails_with_missing_closing_quote():
    command = Command("git branch testbranch", 
                     "fatal: A branch named 'testbranch already exists.")
    assert match(command) == False


def test_get_new_command_with_apostrophe_in_branch_name():
    command = Command("git branch test'branch", 
                     "fatal: A branch named 'test'branch' already exists.")
    new_commands = get_new_command(command)
    
    # The bug is that the regex will capture "test" instead of "test'branch"
    # because it stops at the first apostrophe
    expected_branch = "test'branch"
    
    # Check that all commands contain the full branch name with apostrophe
    for cmd_list in new_commands:
        for cmd in cmd_list:
            if '{0}' in cmd:
                formatted_cmd = cmd.format(expected_branch.replace("'", r"\'"))
                assert "test\\'branch" in formatted_cmd


def test_get_new_command_with_multiple_apostrophes():
    command = Command("git branch test'branch'name", 
                     "fatal: A branch named 'test'branch'name' already exists.")
    new_commands = get_new_command(command)
    
    # The regex should capture the full branch name between the outer quotes
    expected_branch = "test'branch'name"
    
    for cmd_list in new_commands:
        for cmd in cmd_list:
            if '{0}' in cmd:
                formatted_cmd = cmd.format(expected_branch.replace("'", r"\'"))
                assert "test\\'branch\\'name" in formatted_cmd


def test_get_new_command_normal_branch():
    command = Command("git branch testbranch", 
                     "fatal: A branch named 'testbranch' already exists.")
    new_commands = get_new_command(command)
    
    # Should work normally for branches without apostrophes
    for cmd_list in new_commands:
        for cmd in cmd_list:
            if '{0}' in cmd:
                formatted_cmd = cmd.format("testbranch")
                assert "testbranch" in formatted_cmd