import unittest
from thefuck.rules.git_push_force import get_new_command

class TestGitPushForce(unittest.TestCase):
    class Command:
        def __init__(self, script):
            self.script = script

    def test_get_new_command_replaces_push_with_force_with_lease(self):
        # Original behavior replaced by the diff is to use --force-with-lease
        # The current diff changes it to --force, which is less safe
        # We test that the command uses --force-with-lease as expected
        command = self.Command('git push origin master')
        new_command = get_new_command(command)
        # The expected behavior is to have --force-with-lease, not --force
        self.assertIn('push --force-with-lease', new_command)

if __name__ == '__main__':
    unittest.main()
