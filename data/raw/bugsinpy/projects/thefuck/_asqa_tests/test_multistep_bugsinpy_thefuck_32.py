import pytest
from types import SimpleNamespace
from thefuck.rules.ls_lah import match

@pytest.mark.parametrize('script,expected', [
    ('ls', True),                      # exact 'ls'
    ('ls ', True),                     # 'ls ' with space
    ('ls -l', False),                  # 'ls -' present, should be False
    ('ls -lah', False),                # 'ls -' present, should be False
    ('ls -a', False),                  # 'ls -' present, should be False
    ('ls -la', False),                 # 'ls -' present, should be False
    ('ls -lh', False),                 # 'ls -' present, should be False
    ('ls -lh /tmp', False),            # 'ls -' present, should be False
    ('ls /tmp', True),                 # startswith 'ls ' and no 'ls -', True
    ('ls /tmp -l', False),             # contains 'ls -', should be False
    ('ls-l', False),                   # no space after ls, no match
    ('lsx', False),                   # no match
    ('lsx -l', False),                # no match
    ('ls -', False),                  # contains 'ls -', should be False
    ('ls -l -a', False),              # contains 'ls -', should be False
])
def test_match_operator_precedence_bug(script, expected):
    command = SimpleNamespace(script=script)
    settings = {}
    assert match(command, settings) == expected