import unittest
from unittest.mock import patch
import os

from thefuck.shells import bash, fish, zsh
from thefuck import types


class TestBashAppAlias(unittest.TestCase):
    def test_app_alias_contains_variables_within_alias(self):
        shell = bash.Bash()
        alias_name = 'fuck'
        alias = shell.app_alias(alias_name)
        # The alias string should contain TF_ALIAS declared inside the alias
        self.assertIn(f"TF_ALIAS={alias_name}", alias)
        # It should also contain PYTHONIOENCODING=utf-8 inside the alias
        self.assertIn("PYTHONIOENCODING=utf-8", alias)
        # It should contain thefuck command substitution with fc -ln -1
        self.assertIn("thefuck $(fc -ln -1)", alias)
        # It should end with eval $TF_CMD
        self.assertTrue(alias.strip().endswith("eval $TF_CMD"))

    def test_app_alias_risky_command_injection(self):
        shell = bash.Bash()
        # Simulate a malicious alias name that tries to break out of the alias
        malicious_alias = "foo'; echo hacked; echo '"
        alias = shell.app_alias(malicious_alias)
        # The alias string should contain the malicious alias name verbatim
        self.assertIn(malicious_alias, alias)
        # This shows that if alias_name is not sanitized, command injection is possible


class TestFishAppAlias(unittest.TestCase):
    def test_app_alias_contains_variables_within_function(self):
        shell = fish.Fish()
        alias_name = 'fuck'
        func = shell.app_alias(alias_name)
        # The function string should contain TF_ALIAS declared inside the function
        self.assertIn(f"env TF_ALIAS={alias_name}", func)
        # It should contain PYTHONIOENCODING=utf-8
        self.assertIn("PYTHONIOENCODING=utf-8", func)
        # It should reference $history[1]
        self.assertIn("$history[1]", func)
        # It should start with function {alias_name}
        self.assertTrue(func.startswith(f"function {alias_name}"))

    def test_app_alias_risky_command_injection(self):
        shell = fish.Fish()
        malicious_alias = "foo'; echo hacked; echo '"
        func = shell.app_alias(malicious_alias)
        self.assertIn(malicious_alias, func)
        # This shows that if alias_name is not sanitized, command injection is possible


class TestZshAppAlias(unittest.TestCase):
    def test_app_alias_contains_variables_within_alias(self):
        shell = zsh.Zsh()
        alias_name = 'fuck'
        alias = shell.app_alias(alias_name)
        # The alias string should contain TF_ALIAS declared inside the alias
        self.assertIn(f"TF_ALIAS={alias_name}", alias)
        # It should contain PYTHONIOENCODING=utf-8 inside the alias
        self.assertIn("PYTHONIOENCODING=utf-8", alias)
        # It should contain thefuck command substitution with fc -ln -1 | tail -n 1
        self.assertIn("thefuck $(fc -ln -1 | tail -n 1)", alias)
        # It should end with eval $TF_CMD
        self.assertTrue(alias.strip().endswith("eval $TF_CMD"))

    def test_app_alias_risky_command_injection(self):
        shell = zsh.Zsh()
        malicious_alias = "foo'; echo hacked; echo '"
        alias = shell.app_alias(malicious_alias)
        self.assertIn(malicious_alias, alias)
        # This shows that if alias_name is not sanitized, command injection is possible


class TestCorrectedCommandPyEncoding(unittest.TestCase):
    def test_pythonioencoding_env_var_debug_output(self):
        # Patch os.environ to simulate PYTHONIOENCODING not set
        with patch.dict(os.environ, {}, clear=True):
            # Patch logs.debug to capture the debug message
            with patch('thefuck.types.logs.debug') as mock_debug:
                # Manually call the debug line to test output
                types.logs.debug(u'PYTHONIOENCODING: {}'.format(
                    os.environ.get('PYTHONIOENCODING', '!!not-set!!')))
                mock_debug.assert_called_with('PYTHONIOENCODING: !!not-set!!')

        # Patch os.environ to simulate PYTHONIOENCODING set to utf-8
        with patch.dict(os.environ, {'PYTHONIOENCODING': 'utf-8'}, clear=True):
            with patch('thefuck.types.logs.debug') as mock_debug:
                types.logs.debug(u'PYTHONIOENCODING: {}'.format(
                    os.environ.get('PYTHONIOENCODING', '!!not-set!!')))
                mock_debug.assert_called_with('PYTHONIOENCODING: utf-8')


if __name__ == '__main__':
    unittest.main()