import os
import unittest
from thefuck.shells.fish import Fish

class TestFishShell(unittest.TestCase):
    def setUp(self):
        self.fish = Fish()

    def test_get_overridden_aliases_default(self):
        if 'TF_OVERRIDDEN_ALIASES' in os.environ:
            del os.environ['TF_OVERRIDDEN_ALIASES']
        aliases = self.fish._get_overridden_aliases()
        # The default aliases should be exactly these
        self.assertEqual(set(aliases), {'cd', 'grep', 'ls', 'man', 'open'})

    def test_get_overridden_aliases_with_env(self):
        os.environ['TF_OVERRIDDEN_ALIASES'] = 'git, svn , hg'
        aliases = self.fish._get_overridden_aliases()
        # The returned aliases should include the default plus the new ones
        expected = {'cd', 'grep', 'ls', 'man', 'open', 'git', 'svn', 'hg'}
        self.assertEqual(set(aliases), expected)

    def test_get_overridden_aliases_with_empty_env(self):
        os.environ['TF_OVERRIDDEN_ALIASES'] = ''
        aliases = self.fish._get_overridden_aliases()
        # Should return default aliases only
        self.assertEqual(set(aliases), {'cd', 'grep', 'ls', 'man', 'open'})

if __name__ == '__main__':
    unittest.main()
