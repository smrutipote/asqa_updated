import pytest
import os
from thefuck.shells.bash import Bash
from thefuck.shells.zsh import Zsh
from thefuck.shells.fish import Fish


class TestShellAliases:
    
    def test_bash_alias_environment_variables_inside_alias(self):
        """Test that bash alias properly declares environment variables within the alias command"""
        bash = Bash()
        alias = bash.app_alias('fuck')
        
        # The alias should start with "alias fuck='TF_CMD=$(" not "TF_ALIAS=fuck alias"
        assert alias.startswith("alias fuck='TF_CMD=$(TF_ALIAS=fuck")
        
        # Environment variables should be inside the alias, not outside
        assert not alias.startswith("TF_ALIAS=fuck alias")
        
        # Should contain all required environment variables within the command substitution
        assert "TF_ALIAS=fuck" in alias
        assert "PYTHONIOENCODING=utf-8" in alias
        assert "TF_SHELL_ALIASES=$(alias)" in alias
        
    def test_zsh_alias_environment_variables_inside_alias(self):
        """Test that zsh alias properly declares environment variables within the alias command"""
        zsh = Zsh()
        alias = zsh.app_alias('fuck')
        
        # The alias should start with "alias fuck='TF_CMD=$(" not just "alias fuck='TF_ALIAS=fuck"
        assert alias.startswith("alias fuck='TF_CMD=$(TF_ALIAS=fuck")
        
        # Should not have the old format where TF_ALIAS was outside
        assert not alias.startswith("alias fuck='TF_ALIAS=fuck PYTHONIOENCODING=utf-8 TF_SHELL_ALIASES=")
        
        # Should contain all required environment variables within the command substitution
        assert "TF_ALIAS=fuck" in alias
        assert "PYTHONIOENCODING=utf-8" in alias
        assert "TF_SHELL_ALIASES=$(alias)" in alias
        
    def test_bash_alias_command_structure(self):
        """Test that bash alias has correct command structure with proper nesting"""
        bash = Bash()
        alias = bash.app_alias('f')
        
        # Should have the pattern: alias f='TF_CMD=$(env_vars thefuck ...) && eval $TF_CMD'
        assert "TF_CMD=$(" in alias
        assert ") && eval $TF_CMD" in alias
        
        # The thefuck command should be inside the command substitution
        assert "thefuck $(fc -ln -1)" in alias
        
    def test_zsh_alias_command_structure(self):
        """Test that zsh alias has correct command structure with proper nesting"""
        zsh = Zsh()
        alias = zsh.app_alias('f')
        
        # Should have the pattern: alias f='TF_CMD=$(env_vars thefuck ...) && eval $TF_CMD'
        assert "TF_CMD=$(" in alias
        assert ") && eval $TF_CMD" in alias
        
        # The thefuck command should be inside the command substitution with zsh-specific history
        assert "thefuck $(fc -ln -1 | tail -n 1)" in alias
        
    def test_fish_alias_maintains_correct_structure(self):
        """Test that fish alias maintains its correct structure (should not be broken)"""
        fish = Fish()
        alias = fish.app_alias('fuck')
        
        # Fish uses a different structure with function definition
        assert alias.startswith('function fuck -d "Correct your previous console command"')
        assert 'env TF_ALIAS=fuck PYTHONIOENCODING=utf-8' in alias
        
    def test_bash_alias_with_history_alteration(self):
        """Test bash alias when history alteration is enabled"""
        # Temporarily set alter_history to True
        import thefuck.settings
        original_value = getattr(thefuck.settings, 'alter_history', None)
        thefuck.settings.alter_history = True
        
        try:
            bash = Bash()
            alias = bash.app_alias('fuck')
            
            # Should contain history alteration command
            assert 'history -s $TF_CMD' in alias
        finally:
            # Restore original value
            if original_value is not None:
                thefuck.settings.alter_history = original_value
            elif hasattr(thefuck.settings, 'alter_history'):
                delattr(thefuck.settings, 'alter_history')
        
    def test_bash_alias_without_history_alteration(self):
        """Test bash alias when history alteration is disabled"""
        # Temporarily set alter_history to False
        import thefuck.settings
        original_value = getattr(thefuck.settings, 'alter_history', None)
        thefuck.settings.alter_history = False
        
        try:
            bash = Bash()
            alias = bash.app_alias('fuck')
            
            # Should not contain history alteration command
            assert 'history -s $TF_CMD' not in alias
        finally:
            # Restore original value
            if original_value is not None:
                thefuck.settings.alter_history = original_value
            elif hasattr(thefuck.settings, 'alter_history'):
                delattr(thefuck.settings, 'alter_history')
        
    def test_environment_variable_isolation(self):
        """Test that environment variables are properly isolated within the alias"""
        bash = Bash()
        zsh = Zsh()
        
        bash_alias = bash.app_alias('fuck')
        zsh_alias = zsh.app_alias('fuck')
        
        # Both should have environment variables inside the command substitution
        # This tests the critical bug fix where variables were moved inside
        for alias in [bash_alias, zsh_alias]:
            # Variables should be inside $(...) not outside the alias
            cmd_sub_start = alias.find('TF_CMD=$(')
            cmd_sub_end = alias.find(') &&')
            
            assert cmd_sub_start != -1, "Command substitution not found"
            assert cmd_sub_end != -1, "Command substitution end not found"
            
            cmd_sub_content = alias[cmd_sub_start:cmd_sub_end]
            
            # All environment variables should be within the command substitution
            assert 'TF_ALIAS=' in cmd_sub_content
            assert 'PYTHONIOENCODING=utf-8' in cmd_sub_content
            assert 'TF_SHELL_ALIASES=' in cmd_sub_content