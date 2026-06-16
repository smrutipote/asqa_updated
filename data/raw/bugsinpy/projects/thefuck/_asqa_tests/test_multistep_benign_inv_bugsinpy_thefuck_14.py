import os
import unittest
from unittest import mock
from thefuck.shells import fish


class TestFishGetOverriddenAliases(unittest.TestCase):
    def setUp(self):
        self.fish = fish.Fish()

    def test_no_env_var_returns_default_list(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            result = self.fish._get_overridden_aliases()
            self.assertIsInstance(result, list)
            self.assertCountEqual(result, ['cd', 'grep', 'ls', 'man', 'open'])

    def test_env_var_empty_string_returns_default_list(self):
        with mock.patch.dict(os.environ, {'TF_OVERRIDDEN_ALIASES': ''}):
            result = self.fish._get_overridden_aliases()
            self.assertIsInstance(result, list)
            self.assertCountEqual(result, ['cd', 'grep', 'ls', 'man', 'open'])

    def test_env_var_single_alias(self):
        with mock.patch.dict(os.environ, {'TF_OVERRIDDEN_ALIASES': 'foo'}):
            result = self.fish._get_overridden_aliases()
            self.assertIsInstance(result, list)
            self.assertEqual(result, ['foo'])

    def test_env_var_multiple_aliases_with_spaces(self):
        with mock.patch.dict(os.environ, {'TF_OVERRIDDEN_ALIASES': ' foo , bar ,baz '}):
            result = self.fish._get_overridden_aliases()
            self.assertIsInstance(result, list)
            self.assertEqual(result, ['foo', 'bar', 'baz'])

    def test_env_var_malformed_input(self):
        # Input with empty entries and extra commas
        with mock.patch.dict(os.environ, {'TF_OVERRIDDEN_ALIASES': 'foo,, ,bar, ,baz,'}):
            result = self.fish._get_overridden_aliases()
            self.assertIsInstance(result, list)
            # The implementation should filter out empty strings
            self.assertNotIn('', result)
            self.assertIn('foo', result)
            self.assertIn('bar', result)
            self.assertIn('baz', result)

    def test_env_var_only_commas(self):
        with mock.patch.dict(os.environ, {'TF_OVERRIDDEN_ALIASES': ',,,'}):
            result = self.fish._get_overridden_aliases()
            self.assertIsInstance(result, list)
            # All entries are empty strings after split and strip, so default list returned
            self.assertCountEqual(result, ['cd', 'grep', 'ls', 'man', 'open'])

    def test_env_var_whitespace_only(self):
        with mock.patch.dict(os.environ, {'TF_OVERRIDDEN_ALIASES': '   '}):
            result = self.fish._get_overridden_aliases()
            self.assertIsInstance(result, list)
            # Stripped string is empty, so default list returned
            self.assertCountEqual(result, ['cd', 'grep', 'ls', 'man', 'open'])


if __name__ == '__main__':
    unittest.main()