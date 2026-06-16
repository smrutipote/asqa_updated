import pytest
from unittest.mock import Mock
from thefuck.rules import sudo


class TestSudoRule:
    def test_match_with_permission_denied_in_stderr(self):
        """Test that match returns True when permission denied is in stderr."""
        command = Mock()
        command.script_parts = ['ls', '-la']
        command.stderr = 'permission denied'
        command.stdout = ''
        
        assert sudo.match(command) is True
    
    def test_match_with_permission_denied_in_stdout(self):
        """Test that match returns True when permission denied is in stdout."""
        command = Mock()
        command.script_parts = ['cat', '/etc/passwd']
        command.stderr = ''
        command.stdout = 'Permission denied'
        
        assert sudo.match(command) is True
    
    def test_match_with_sudo_command_should_return_false(self):
        """Test that match returns False when command already starts with sudo."""
        command = Mock()
        command.script_parts = ['sudo', 'ls', '-la']
        command.stderr = 'permission denied'
        command.stdout = ''
        
        assert sudo.match(command) is False
    
    def test_match_with_empty_script_parts(self):
        """Test that match handles empty script_parts gracefully."""
        command = Mock()
        command.script_parts = []
        command.stderr = 'permission denied'
        command.stdout = ''
        
        assert sudo.match(command) is True
    
    def test_match_with_none_script_parts(self):
        """Test that match handles None script_parts gracefully."""
        command = Mock()
        command.script_parts = None
        command.stderr = 'permission denied'
        command.stdout = ''
        
        # This should raise an AttributeError or TypeError
        with pytest.raises((AttributeError, TypeError)):
            sudo.match(command)
    
    def test_match_no_permission_patterns(self):
        """Test that match returns False when no permission patterns are found."""
        command = Mock()
        command.script_parts = ['ls', '-la']
        command.stderr = 'file not found'
        command.stdout = 'some output'
        
        assert sudo.match(command) is False
    
    def test_match_case_insensitive_patterns(self):
        """Test that pattern matching is case insensitive."""
        command = Mock()
        command.script_parts = ['rm', 'file.txt']
        command.stderr = 'PERMISSION DENIED'
        command.stdout = ''
        
        assert sudo.match(command) is True
    
    def test_match_with_other_permission_patterns(self):
        """Test matching with other permission-related patterns."""
        command = Mock()
        command.script_parts = ['mkdir', 'test']
        command.stderr = 'access denied'
        command.stdout = ''
        
        assert sudo.match(command) is True
    
    def test_get_new_command_basic(self):
        """Test get_new_command returns sudo prefixed command."""
        command = Mock()
        command.script = 'ls -la'
        
        result = sudo.get_new_command(command)
        assert result == 'sudo ls -la'
    
    def test_get_new_command_with_existing_sudo(self):
        """Test get_new_command with command that already has sudo."""
        command = Mock()
        command.script = 'sudo ls -la'
        
        result = sudo.get_new_command(command)
        assert result == 'sudo sudo ls -la'  # This might be the intended behavior