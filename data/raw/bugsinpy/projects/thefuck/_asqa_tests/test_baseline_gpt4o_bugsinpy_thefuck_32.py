import unittest

class Command:
    def __init__(self, script):
        self.script = script

# The function under test
from thefuck.rules.ls_lah import match

class TestLsLahMatch(unittest.TestCase):
    def test_match_exact_ls(self):
        cmd = Command('ls')
        self.assertTrue(match(cmd, None))

    def test_match_ls_with_space(self):
        cmd = Command('ls something')
        self.assertTrue(match(cmd, None))

    def test_no_match_ls_dash(self):
        cmd = Command('ls -l')
        self.assertFalse(match(cmd, None))

    def test_no_match_ls_dash_in_middle(self):
        cmd = Command('ls something -l')
        self.assertFalse(match(cmd, None))

    def test_no_match_unrelated_command(self):
        cmd = Command('echo ls')
        self.assertFalse(match(cmd, None))

    def test_match_ls_with_multiple_spaces(self):
        cmd = Command('ls  something')
        self.assertTrue(match(cmd, None))

    def test_match_ls_with_dash_not_immediately_after_ls(self):
        # This should not match because 'ls -' is in the string
        cmd = Command('ls something -a')
        self.assertFalse(match(cmd, None))

    def test_match_ls_with_dash_in_argument(self):
        # This should not match because 'ls -' is in the string
        cmd = Command('ls -a')
        self.assertFalse(match(cmd, None))

if __name__ == '__main__':
    unittest.main()
