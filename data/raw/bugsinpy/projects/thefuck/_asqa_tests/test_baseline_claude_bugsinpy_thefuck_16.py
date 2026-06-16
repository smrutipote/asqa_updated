import os
import pytest
from unittest.mock import patch, MagicMock
from thefuck.shells.bash import Bash
from thefuck.shells.zsh import Zsh
from thefuck.shells.fish import Fish
from thefuck.types import CorrectedCommand
from thefuck import settings


class TestShellAliases:
    def test_bash_alias_structure(self):
        """Test that bash alias has correct structure with variables inside alias"""
        bash = Bash()
        alias = bash.app_alias('fuck')
        
        # Check that TF_CMD is assigned within the alias
        assert "alias fuck='TF_CMD=$(" in alias
        # Check that TF_ALIAS is set within the command substitution
        assert "TF_ALIAS=fuck" in alias
        # Check that PYTHONIOENCODING is set within the command substitution
        assert "PYTHONIOENCODING=utf-8" in alias
        # Check that TF_SHELL_ALIASES is set within the command substitution
        assert "TF_SHELL_ALIASES=$(alias)" in alias
        # Check that the command ends with eval
        assert "eval $TF_CMD" in alias
        
    def test_zsh_alias_structure(self):
        """Test that zsh alias has correct structure with variables inside alias"""
        zsh = Zsh()
        alias = zsh.app_alias('fuck')
        
        # Check that TF_CMD is assigned within the alias
        assert "alias fuck='TF_CMD=$(" in alias
        # Check that TF_ALIAS is set within the command substitution
        assert "TF_ALIAS=fuck" in alias
        # Check that PYTHONIOENCODING is set within the command substitution
        assert "PYTHONIOENCODING=utf-8" in alias
        # Check that TF_SHELL_ALIASES is set within the command substitution
        assert "TF_SHELL_ALIASES=$(alias)" in alias
        # Check that the command ends with eval
        assert "eval $TF_CMD" in alias
        
    def test_fish_alias_structure(self):
        """Test that fish function has correct structure"""
        fish = Fish()
        alias = fish.app_alias('fuck')
        
        # Check that it's a function definition
        assert "function fuck" in alias
        # Check that TF_ALIAS is set in the env command
        assert "env TF_ALIAS=fuck" in alias
        # Check that PYTHONIOENCODING is set
        assert "PYTHONIOENCODING=utf-8" in alias
        
    def test_bash_alias_variable_scoping(self):
        """Test that bash alias variables are properly scoped within the alias"""
        bash = Bash()
        alias = bash.app_alias('test_alias')
        
        # The old version would have TF_ALIAS set outside the alias
        # The new version should have it inside the command substitution
        assert not alias.startswith('TF_ALIAS=')
        assert 'TF_CMD=$(TF_ALIAS=' in alias
        
    def test_zsh_alias_variable_scoping(self):
        """Test that zsh alias variables are properly scoped within the alias"""
        zsh = Zsh()
        alias = zsh.app_alias('test_alias')
        
        # The old version would have variables set outside the command substitution
        # The new version should have them inside
        assert not alias.startswith('alias test_alias=\'TF_ALIAS=')
        assert 'TF_CMD=$(TF_ALIAS=' in alias
        
    @patch('thefuck.settings.alter_history', True)
    def test_bash_alias_with_history_alteration(self):
        """Test bash alias when history alteration is enabled"""
        bash = Bash()
        alias = bash.app_alias('fuck')
        
        # Should contain history alteration code
        assert 'history -s $TF_CMD' in alias
        
    @patch('thefuck.settings.alter_history', False)
    def test_bash_alias_without_history_alteration(self):
        """Test bash alias when history alteration is disabled"""
        bash = Bash()
        alias = bash.app_alias('fuck')
        
        # Should not contain history alteration code
        assert 'history -s' not in alias
        
    def test_corrected_command_debug_message(self):
        """Test that CorrectedCommand uses the new debug message format"""
        with patch('thefuck.logs.debug') as mock_debug, \
             patch('builtins.print') as mock_print, \
             patch.dict(os.environ, {'PYTHONIOENCODING': 'utf-8'}):
            
            cmd = CorrectedCommand('echo test', None, True)
            cmd.run(MagicMock())
            
            # Check that debug was called with the new format
            mock_debug.assert_called_with('PYTHONIOENCODING: utf-8')
            
    def test_corrected_command_debug_message_not_set(self):
        """Test debug message when PYTHONIOENCODING is not set"""
        with patch('thefuck.logs.debug') as mock_debug, \
             patch('builtins.print') as mock_print, \
             patch.dict(os.environ, {}, clear=True):
            
            cmd = CorrectedCommand('echo test', None, True)
            cmd.run(MagicMock())
            
            # Check that debug was called with the new not-set indicator
            mock_debug.assert_called_with('PYTHONIOENCODING: !!not-set!!')
            
    def test_alias_command_substitution_syntax(self):
        """Test that command substitution syntax is correct in aliases"""
        bash = Bash()
        zsh = Zsh()
        
        bash_alias = bash.app_alias('fuck')
        zsh_alias = zsh.app_alias('fuck')
        
        # Both should use $(...) syntax for command substitution
        assert 'TF_CMD=$(' in bash_alias
        assert 'TF_CMD=$(' in zsh_alias
        
        # Check that the command substitution is properly closed
        assert bash_alias.count('$(') == bash_alias.count(')')
        assert zsh_alias.count('$(') == zsh_alias.count(')')