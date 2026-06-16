import os
import unittest
from thefuck.shells.fish import Fish

class TestFishShell(unittest.TestCase):
    def setUp(self):
        self.fish = Fish()

    def test_get_overridden_aliases_with_env_var(self):
        os.environ['TF_OVERRIDDEN_ALIASES'] = 'git, svn , hg'
        expected = ['git', 'svn', 'hg']
        result = self.fish._get_overridden_aliases()
        self.assertEqual(result, expected)

    def test_get_overridden_aliases_with_empty_env_var(self):
        os.environ['TF_OVERRIDDEN_ALIASES'] = ''
        expected = ['cd', 'grep', 'ls', 'man', 'open']
        result = self.fish._get_overridden_aliases()
        self.assertEqual(result, expected)

    def test_get_overridden_aliases_env_var_not_set(self):
        if 'TF_OVERRIDDEN_ALIASES' in os.environ:
            del os.environ['TF_OVERRIDDEN_ALIASES']
        expected = ['cd', 'grep', 'ls', 'man', 'open']
        result = self.fish._get_overridden_aliases()
        self.assertEqual(result, expected)

if __name__ == '__main__':
    unittest.main()
