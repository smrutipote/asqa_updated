import os
import pytest
from unittest.mock import patch
from thefuck.shells.bash import Bash


def test_get_aliases_with_missing_tf_shell_aliases_env_var():
    """Test that get_aliases handles missing TF_SHELL_ALIASES environment variable"""
    bash = Bash()
    
    # Ensure TF_SHELL_ALIASES is not set
    with patch.dict(os.environ, {}, clear=True):
        if 'TF_SHELL_ALIASES' in os.environ:
            del os.environ['TF_SHELL_ALIASES']
        
        aliases = bash.get_aliases()
        assert aliases == {}


def test_get_aliases_with_empty_tf_shell_aliases():
    """Test that get_aliases handles empty TF_SHELL_ALIASES environment variable"""
    bash = Bash()
    
    with patch.dict(os.environ, {'TF_SHELL_ALIASES': ''}):
        aliases = bash.get_aliases()
        assert aliases == {}


def test_get_aliases_with_valid_aliases():
    """Test that get_aliases correctly parses valid aliases from TF_SHELL_ALIASES"""
    bash = Bash()
    
    test_aliases = "alias ll='ls -la'\nalias grep='grep --color=auto'\nalias la='ls -A'"
    
    with patch.dict(os.environ, {'TF_SHELL_ALIASES': test_aliases}):
        aliases = bash.get_aliases()
        expected = {
            'll': 'ls -la',
            'grep': 'grep --color=auto',
            'la': 'ls -A'
        }
        assert aliases == expected


def test_get_aliases_with_malformed_aliases():
    """Test that get_aliases handles malformed alias entries"""
    bash = Bash()
    
    test_aliases = "alias ll='ls -la'\nmalformed_line_without_equals\nalias grep='grep --color=auto'"
    
    with patch.dict(os.environ, {'TF_SHELL_ALIASES': test_aliases}):
        aliases = bash.get_aliases()
        expected = {
            'll': 'ls -la',
            'grep': 'grep --color=auto'
        }
        assert aliases == expected


def test_get_aliases_with_empty_lines():
    """Test that get_aliases handles empty lines in TF_SHELL_ALIASES"""
    bash = Bash()
    
    test_aliases = "alias ll='ls -la'\n\n\nalias grep='grep --color=auto'\n"
    
    with patch.dict(os.environ, {'TF_SHELL_ALIASES': test_aliases}):
        aliases = bash.get_aliases()
        expected = {
            'll': 'ls -la',
            'grep': 'grep --color=auto'
        }
        assert aliases == expected


def test_app_alias_includes_tf_shell_aliases():
    """Test that app_alias includes TF_SHELL_ALIASES in the generated alias"""
    bash = Bash()
    
    alias_result = bash.app_alias('fuck')
    
    assert 'TF_SHELL_ALIASES=$(alias)' in alias_result
    assert 'thefuck $(fc -ln -1)' in alias_result