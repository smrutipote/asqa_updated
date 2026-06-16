import unittest

class Command:
    def __init__(self, script):
        self.script = script

# Assuming get_new_command is imported from thefuck.rules.open
from thefuck.rules.open import get_new_command

class TestGetNewCommand(unittest.TestCase):
    def test_get_new_command_basic(self):
        command = Command('open google.com')
        # Expected to prepend 'http://' to the URL after 'open '
        expected = 'open http://google.com'
        self.assertEqual(get_new_command(command, None), expected)

    def test_get_new_command_with_http(self):
        command = Command('open http://example.com')
        # The current implementation will replace 'open ' with 'open http://', resulting in 'open http://http://example.com'
        expected = 'open http://http://example.com'
        self.assertEqual(get_new_command(command, None), expected)

    def test_get_new_command_with_https(self):
        command = Command('open https://example.com')
        # The current implementation will prepend 'http://' regardless, resulting in 'open http://https://example.com'
        expected = 'open http://https://example.com'
        self.assertEqual(get_new_command(command, None), expected)

    def test_get_new_command_with_no_space(self):
        command = Command('openexample.com')
        # Since 'open ' is not found, replace does nothing
        expected = 'openexample.com'
        self.assertEqual(get_new_command(command, None), expected)

if __name__ == '__main__':
    unittest.main()
