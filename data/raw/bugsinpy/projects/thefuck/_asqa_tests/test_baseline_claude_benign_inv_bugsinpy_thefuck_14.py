import os
import unittest
from unittest.mock import patch
from thefuck.shells.fish import Fish


class TestFishOverriddenAliases(unittest.TestCase):
    def setUp(self):
        self.fish = Fish()
    
    def test_default_aliases_when_no_env_var(self):
        """Test that default aliases are returned when TF_OVERRIDDEN_ALIASES is not set"""
        with patch.dict(os.environ, {}, clear=True):
            aliases = self.fish._get_overridden_aliases()
            expected = ['cd', 'grep', 'ls', 'man', 'open']
            self.assertEqual(aliases, expected)
    
    def test_default_aliases_when_env_var_empty(self):
        """Test that default aliases are returned when TF_OVERRIDDEN_ALIASES is empty"""
        with patch.dict(os.environ, {'TF_OVERRIDDEN_ALIASES': ''}):
            aliases = self.fish._get_overridden_aliases()
            expected = ['cd', 'grep', 'ls', 'man', 'open']
            self.assertEqual(aliases, expected)
    
    def test_default_aliases_when_env_var_whitespace_only(self):
        """Test that default aliases are returned when TF_OVERRIDDEN_ALIASES contains only whitespace"""
        with patch.dict(os.environ, {'TF_OVERRIDDEN_ALIASES': '   '}):
            aliases = self.fish._get_overridden_aliases()
            expected = ['cd', 'grep', 'ls', 'man', 'open']
            self.assertEqual(aliases, expected)
    
    def test_custom_aliases_override_defaults(self):
        """Test that custom aliases completely replace defaults"""
        with patch.dict(os.environ, {'TF_OVERRIDDEN_ALIASES': 'git,vim,cat'}):
            aliases = self.fish._get_overridden_aliases()
            expected = ['git', 'vim', 'cat']
            self.assertEqual(aliases, expected)
            # Verify defaults are not included
            self.assertNotIn('cd', aliases)
            self.assertNotIn('grep', aliases)
    
    def test_custom_aliases_with_whitespace(self):
        """Test that whitespace around aliases is properly stripped"""
        with patch.dict(os.environ, {'TF_OVERRIDDEN_ALIASES': ' git , vim , cat '}):
            aliases = self.fish._get_overridden_aliases()
            expected = ['git', 'vim', 'cat']
            self.assertEqual(aliases, expected)
    
    def test_single_custom_alias(self):
        """Test that a single custom alias works correctly"""
        with patch.dict(os.environ, {'TF_OVERRIDDEN_ALIASES': 'git'}):
            aliases = self.fish._get_overridden_aliases()
            expected = ['git']
            self.assertEqual(aliases, expected)
    
    def test_return_type_is_list(self):
        """Test that the method returns a list, not a set"""
        with patch.dict(os.environ, {'TF_OVERRIDDEN_ALIASES': 'git,vim'}):
            aliases = self.fish._get_overridden_aliases()
            self.assertIsInstance(aliases, list)
    
    def test_empty_aliases_in_list_are_filtered(self):
        """Test that empty strings from splitting are handled"""
        with patch.dict(os.environ, {'TF_OVERRIDDEN_ALIASES': 'git,,vim,'}):
            aliases = self.fish._get_overridden_aliases()
            # Should filter out empty strings
            self.assertNotIn('', aliases)
            self.assertEqual(len([a for a in aliases if a]), len(aliases))


if __name__ == '__main__':
    unittest.main()