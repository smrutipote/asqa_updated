import os
import pytest
from unittest.mock import patch
from thefuck.shells.fish import Fish


class TestFishGetOverriddenAliases:
    def setup_method(self):
        self.fish = Fish()
    
    def test_default_aliases_when_no_env_var(self):
        """Test that default aliases are returned when TF_OVERRIDDEN_ALIASES is not set"""
        with patch.dict(os.environ, {}, clear=True):
            result = self.fish._get_overridden_aliases()
            expected = {'cd', 'grep', 'ls', 'man', 'open'}
            assert result == expected
    
    def test_default_aliases_when_empty_env_var(self):
        """Test that default aliases are returned when TF_OVERRIDDEN_ALIASES is empty"""
        with patch.dict(os.environ, {'TF_OVERRIDDEN_ALIASES': ''}):
            result = self.fish._get_overridden_aliases()
            expected = {'cd', 'grep', 'ls', 'man', 'open'}
            assert result == expected
    
    def test_custom_aliases_added_to_defaults(self):
        """Test that custom aliases are added to default set"""
        with patch.dict(os.environ, {'TF_OVERRIDDEN_ALIASES': 'vim,git'}):
            result = self.fish._get_overridden_aliases()
            expected = {'cd', 'grep', 'ls', 'man', 'open', 'vim', 'git'}
            assert result == expected
    
    def test_whitespace_handling(self):
        """Test that whitespace around aliases is properly stripped"""
        with patch.dict(os.environ, {'TF_OVERRIDDEN_ALIASES': ' vim , git , nano '}):
            result = self.fish._get_overridden_aliases()
            expected = {'cd', 'grep', 'ls', 'man', 'open', 'vim', 'git', 'nano'}
            assert result == expected
    
    def test_empty_alias_handling(self):
        """Test behavior with empty aliases in the list"""
        with patch.dict(os.environ, {'TF_OVERRIDDEN_ALIASES': 'vim,,git,'}):
            result = self.fish._get_overridden_aliases()
            # Empty strings after strip() should be added to set
            expected = {'cd', 'grep', 'ls', 'man', 'open', 'vim', 'git', ''}
            assert result == expected
    
    def test_duplicate_aliases(self):
        """Test that duplicate aliases don't cause issues (set behavior)"""
        with patch.dict(os.environ, {'TF_OVERRIDDEN_ALIASES': 'cd,vim,cd,ls'}):
            result = self.fish._get_overridden_aliases()
            expected = {'cd', 'grep', 'ls', 'man', 'open', 'vim'}
            assert result == expected
    
    def test_return_type_is_set_not_list(self):
        """Test that the method returns a set, not a list as before"""
        with patch.dict(os.environ, {'TF_OVERRIDDEN_ALIASES': 'vim'}):
            result = self.fish._get_overridden_aliases()
            assert isinstance(result, set)
            assert not isinstance(result, list)
    
    def test_original_behavior_compatibility(self):
        """Test that the new implementation produces different behavior than original"""
        # This test demonstrates the bug - empty string gets added to set
        with patch.dict(os.environ, {'TF_OVERRIDDEN_ALIASES': ''}):
            result = self.fish._get_overridden_aliases()
            # New implementation adds empty string to set
            assert '' in result
            # Original would have returned just the defaults without empty string
