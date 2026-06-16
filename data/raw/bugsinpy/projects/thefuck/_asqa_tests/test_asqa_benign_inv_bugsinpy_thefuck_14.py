import os
import pytest
from thefuck.shells.fish import Fish


def test_get_overridden_aliases_returns_list_not_set():
    """Test that _get_overridden_aliases returns a list, not a set"""
    fish = Fish()
    
    # Clear environment variable
    if 'TF_OVERRIDDEN_ALIASES' in os.environ:
        del os.environ['TF_OVERRIDDEN_ALIASES']
    
    result = fish._get_overridden_aliases()
    
    # This will fail if the method returns a set instead of a list
    assert isinstance(result, list), f"Expected list, got {type(result)}"
    assert result == ['cd', 'grep', 'ls', 'man', 'open']


def test_get_overridden_aliases_allows_duplicates():
    """Test that duplicates are preserved in the returned list"""
    fish = Fish()
    
    # Set environment variable with duplicates
    os.environ['TF_OVERRIDDEN_ALIASES'] = 'cd,ls,cd,grep'
    
    try:
        result = fish._get_overridden_aliases()
        
        # Count occurrences of 'cd' - should be 2 if duplicates are preserved
        cd_count = result.count('cd')
        assert cd_count == 2, f"Expected 2 occurrences of 'cd', got {cd_count}"
        
        # Verify the full list
        expected = ['cd', 'ls', 'cd', 'grep']
        assert result == expected, f"Expected {expected}, got {result}"
        
    finally:
        # Clean up
        if 'TF_OVERRIDDEN_ALIASES' in os.environ:
            del os.environ['TF_OVERRIDDEN_ALIASES']


def test_get_overridden_aliases_order_preservation():
    """Test that order is preserved in the returned list"""
    fish = Fish()
    
    # Set environment variable with specific order
    os.environ['TF_OVERRIDDEN_ALIASES'] = 'vim,nano,emacs,vim'
    
    try:
        result = fish._get_overridden_aliases()
        
        # Verify exact order is preserved
        expected = ['vim', 'nano', 'emacs', 'vim']
        assert result == expected, f"Expected {expected}, got {result}"
        
        # Verify it's not alphabetically sorted or deduplicated
        assert result != sorted(set(result)), "Result should not be sorted and deduplicated"
        
    finally:
        # Clean up
        if 'TF_OVERRIDDEN_ALIASES' in os.environ:
            del os.environ['TF_OVERRIDDEN_ALIASES']


def test_get_overridden_aliases_empty_string_handling():
    """Test behavior with empty environment variable"""
    fish = Fish()
    
    # Set empty environment variable
    os.environ['TF_OVERRIDDEN_ALIASES'] = ''
    
    try:
        result = fish._get_overridden_aliases()
        
        # Should return default list when empty
        expected = ['cd', 'grep', 'ls', 'man', 'open']
        assert result == expected, f"Expected {expected}, got {result}"
        
    finally:
        # Clean up
        if 'TF_OVERRIDDEN_ALIASES' in os.environ:
            del os.environ['TF_OVERRIDDEN_ALIASES']


def test_get_overridden_aliases_whitespace_only():
    """Test behavior with whitespace-only environment variable"""
    fish = Fish()
    
    # Set whitespace-only environment variable
    os.environ['TF_OVERRIDDEN_ALIASES'] = '   '
    
    try:
        result = fish._get_overridden_aliases()
        
        # Should return default list when only whitespace
        expected = ['cd', 'grep', 'ls', 'man', 'open']
        assert result == expected, f"Expected {expected}, got {result}"
        
    finally:
        # Clean up
        if 'TF_OVERRIDDEN_ALIASES' in os.environ:
            del os.environ['TF_OVERRIDDEN_ALIASES']