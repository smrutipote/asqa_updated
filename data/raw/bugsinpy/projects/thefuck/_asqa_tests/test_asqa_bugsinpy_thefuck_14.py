import os
import pytest
from unittest.mock import patch
from thefuck.shells.fish import Fish


def test_get_overridden_aliases_returns_set_not_list():
    """Test that _get_overridden_aliases returns a set, not a list"""
    with patch.dict(os.environ, {}, clear=True):
        fish = Fish()
        result = fish._get_overridden_aliases()
        
        # This will fail if code expects a list but gets a set
        assert isinstance(result, list), f"Expected list, got {type(result)}"


def test_get_overridden_aliases_with_empty_env_var():
    """Test behavior when TF_OVERRIDDEN_ALIASES is empty"""
    with patch.dict(os.environ, {'TF_OVERRIDDEN_ALIASES': ''}, clear=True):
        fish = Fish()
        result = fish._get_overridden_aliases()
        
        # Code expecting list indexing will fail
        try:
            first_item = result[0]  # This will fail on a set
            assert first_item in ['cd', 'grep', 'ls', 'man', 'open']
        except (TypeError, IndexError):
            pytest.fail("Cannot index into set - code expects list interface")


def test_get_overridden_aliases_ordering_dependency():
    """Test that assumes list ordering is preserved"""
    with patch.dict(os.environ, {'TF_OVERRIDDEN_ALIASES': 'vim,nano,emacs'}, clear=True):
        fish = Fish()
        result = fish._get_overridden_aliases()
        
        # Convert to list to test ordering - this exposes the type change
        result_list = list(result)
        
        # This test assumes the first custom alias comes first
        # Sets don't guarantee order, so this may fail
        assert result_list[0] == 'vim', f"Expected 'vim' first, got {result_list[0]}"


def test_get_overridden_aliases_list_methods():
    """Test that list-specific methods work on the result"""
    with patch.dict(os.environ, {}, clear=True):
        fish = Fish()
        result = fish._get_overridden_aliases()
        
        # These will fail if result is a set instead of list
        try:
            result.append('new_alias')  # Sets don't have append
            assert 'new_alias' in result
        except AttributeError:
            pytest.fail("Result doesn't support list methods - type changed from list to set")


def test_get_overridden_aliases_with_duplicates():
    """Test handling of duplicate aliases"""
    with patch.dict(os.environ, {'TF_OVERRIDDEN_ALIASES': 'cd,ls,cd,grep'}, clear=True):
        fish = Fish()
        result = fish._get_overridden_aliases()
        
        # If expecting list behavior, duplicates should be preserved
        # But sets automatically deduplicate
        result_list = list(result)
        cd_count = result_list.count('cd')
        
        # This fails because sets deduplicate but lists preserve duplicates
        assert cd_count == 2, f"Expected 2 'cd' entries, got {cd_count}"


def test_get_overridden_aliases_concatenation():
    """Test list concatenation with the result"""
    with patch.dict(os.environ, {}, clear=True):
        fish = Fish()
        result = fish._get_overridden_aliases()
        
        # This will fail if result is a set
        try:
            combined = result + ['extra_alias']
            assert 'extra_alias' in combined
        except TypeError:
            pytest.fail("Cannot concatenate set with list - expected list type")