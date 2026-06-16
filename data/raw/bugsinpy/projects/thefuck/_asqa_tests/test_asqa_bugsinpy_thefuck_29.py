import pytest
from thefuck.types import Settings


def test_settings_update_preserves_existing_values():
    """Test that update() preserves existing settings values when new kwargs are provided."""
    original_settings = Settings({'debug': True, 'priority': 'high'})
    
    # This should preserve the original values and only add new ones
    updated_settings = original_settings.update(debug=False, new_option='test')
    
    # The bug causes existing values to be overwritten by kwargs
    # This assertion will fail with the buggy implementation
    assert updated_settings['debug'] == True
    assert updated_settings['priority'] == 'high'
    assert updated_settings['new_option'] == 'test'


def test_settings_update_adds_new_values():
    """Test that update() adds new values from kwargs."""
    original_settings = Settings({'existing': 'value'})
    
    updated_settings = original_settings.update(new_key='new_value', another='test')
    
    assert updated_settings['existing'] == 'value'
    assert updated_settings['new_key'] == 'new_value'
    assert updated_settings['another'] == 'test'


def test_settings_update_empty_kwargs():
    """Test that update() with empty kwargs returns identical settings."""
    original_settings = Settings({'key1': 'value1', 'key2': 'value2'})
    
    updated_settings = original_settings.update()
    
    assert updated_settings['key1'] == 'value1'
    assert updated_settings['key2'] == 'value2'
    assert len(updated_settings) == 2


def test_settings_update_overwrites_behavior():
    """Test the specific bug where kwargs take precedence over existing settings."""
    original_settings = Settings({'timeout': 30, 'retries': 3})
    
    # With the bug, kwargs values will overwrite existing settings
    updated_settings = original_settings.update(timeout=10)
    
    # This will fail with the buggy implementation because timeout becomes 10
    assert updated_settings['timeout'] == 30
    assert updated_settings['retries'] == 3