import os
import pytest
from thefuck.shells import fish


class DummyFish(fish.Fish):
    def _get_overridden_aliases(self):
        # Use the original method from fish.Fish for testing
        return super()._get_overridden_aliases()


@pytest.mark.parametrize(
    "env_value,expected_contains,expected_not_contains",
    [
        # When env var is empty string, the returned set should NOT contain empty string
        ("", {'cd', 'grep', 'ls', 'man', 'open'}, {''}),
        # When env var contains only commas (empty entries), empty strings should not be present
        (",,,", {'cd', 'grep', 'ls', 'man', 'open'}, {''}),
        # When env var contains valid aliases plus empty entries, empty strings should not be present
        ("alias1,,alias2,", {'cd', 'grep', 'ls', 'man', 'open', 'alias1', 'alias2'}, {''}),
        # When env var contains only whitespace entries, empty strings should not be present
        ("  ,  , ", {'cd', 'grep', 'ls', 'man', 'open'}, {''}),
    ],
)
def test_get_overridden_aliases_handles_empty_and_empty_entries(env_value, expected_contains, expected_not_contains):
    # Backup original environment variable
    original = os.environ.get('TF_OVERRIDDEN_ALIASES')
    try:
        os.environ['TF_OVERRIDDEN_ALIASES'] = env_value
        f = DummyFish()
        result = f._get_overridden_aliases()

        # Result should be a set (per new implementation)
        assert isinstance(result, set)

        # The default aliases should always be present
        assert expected_contains.issubset(result)

        # The result should NOT contain empty strings or strings that are only whitespace
        for invalid in expected_not_contains:
            assert invalid not in result
        assert '' not in result
        assert ' ' not in result
        assert '  ' not in result

    finally:
        # Restore original environment variable
        if original is None:
            os.environ.pop('TF_OVERRIDDEN_ALIASES', None)
        else:
            os.environ['TF_OVERRIDDEN_ALIASES'] = original


def test_get_overridden_aliases_returns_all_aliases():
    # Test that all aliases from env var are included and stripped
    env_value = "  alias1 , alias2,alias3  "
    original = os.environ.get('TF_OVERRIDDEN_ALIASES')
    try:
        os.environ['TF_OVERRIDDEN_ALIASES'] = env_value
        f = DummyFish()
        result = f._get_overridden_aliases()

        # Should include default aliases
        for alias in ['cd', 'grep', 'ls', 'man', 'open']:
            assert alias in result

        # Should include stripped aliases from env var
        for alias in ['alias1', 'alias2', 'alias3']:
            assert alias in result

        # Should not include unstripped aliases
        assert '  alias1 ' not in result
        assert ' alias2' not in result
        assert 'alias3  ' not in result

    finally:
        if original is None:
            os.environ.pop('TF_OVERRIDDEN_ALIASES', None)
        else:
            os.environ['TF_OVERRIDDEN_ALIASES'] = original