import pytest
from thefuck.rules.ls_lah import match, get_new_command

class MockCommand:
    def __init__(self, script):
        self.script = script

def test_match_exact_ls():
    """Test that 'ls' exactly matches"""
    command = MockCommand('ls')
    assert match(command, {}) == True

def test_match_ls_with_space():
    """Test that 'ls ' matches"""
    command = MockCommand('ls ')
    assert match(command, {}) == True

def test_match_ls_with_arguments():
    """Test that 'ls file.txt' matches"""
    command = MockCommand('ls file.txt')
    assert match(command, {}) == True

def test_no_match_ls_with_flags():
    """Test that 'ls -l' does not match"""
    command = MockCommand('ls -l')
    assert match(command, {}) == False

def test_no_match_ls_with_multiple_flags():
    """Test that 'ls -la' does not match"""
    command = MockCommand('ls -la')
    assert match(command, {}) == False

def test_no_match_other_commands():
    """Test that other commands don't match"""
    command = MockCommand('cat file.txt')
    assert match(command, {}) == False

def test_no_match_commands_containing_ls():
    """Test that commands containing 'ls' but not starting with it don't match"""
    command = MockCommand('false')
    assert match(command, {}) == False

def test_operator_precedence_bug():
    """Test that exposes the operator precedence bug"""
    # This should NOT match because it contains 'ls -'
    # But due to operator precedence, it will incorrectly match
    command = MockCommand('ls -l')
    result = match(command, {})
    # The bug causes this to return True when it should return False
    # because the 'and not' only applies to the second condition
    assert result == False, "Commands with 'ls -' should not match"

def test_edge_case_ls_in_middle():
    """Test commands that contain 'ls' but don't start with it"""
    command = MockCommand('echo ls')
    assert match(command, {}) == False

def test_get_new_command():
    """Test that get_new_command works correctly"""
    command = MockCommand('ls')
    result = get_new_command(command, {})
    assert result == 'ls -lah'

if __name__ == '__main__':
    pytest.main([__file__])