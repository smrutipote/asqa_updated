import pytest
from unittest.mock import patch, MagicMock
from thefuck.shells.fish import _get_aliases


def test_get_aliases_with_equals_separator():
    """Test that aliases with equals separator are parsed correctly"""
    mock_proc = MagicMock()
    mock_proc.stdout.read.return_value = b'alias ll=ls -la\nalias grep=grep --color=auto'
    
    with patch('thefuck.shells.fish.Popen', return_value=mock_proc):
        aliases = _get_aliases([])
    
    assert 'll' in aliases
    assert aliases['ll'] == 'ls -la'
    assert 'grep' in aliases
    assert aliases['grep'] == 'grep --color=auto'


def test_get_aliases_with_space_separator():
    """Test that aliases with space separator are parsed correctly"""
    mock_proc = MagicMock()
    mock_proc.stdout.read.return_value = b'alias ll ls -la\nalias grep grep --color=auto'
    
    with patch('thefuck.shells.fish.Popen', return_value=mock_proc):
        aliases = _get_aliases([])
    
    assert 'll' in aliases
    assert aliases['ll'] == 'ls -la'
    assert 'grep' in aliases
    assert aliases['grep'] == 'grep --color=auto'


def test_get_aliases_mixed_separators():
    """Test that aliases with mixed separators are parsed correctly"""
    mock_proc = MagicMock()
    mock_proc.stdout.read.return_value = b'alias ll=ls -la\nalias grep grep --color=auto'
    
    with patch('thefuck.shells.fish.Popen', return_value=mock_proc):
        aliases = _get_aliases([])
    
    assert 'll' in aliases
    assert aliases['ll'] == 'ls -la'
    assert 'grep' in aliases
    assert aliases['grep'] == 'grep --color=auto'


def test_get_aliases_empty_output():
    """Test that empty alias output returns empty dict"""
    mock_proc = MagicMock()
    mock_proc.stdout.read.return_value = b''
    
    with patch('thefuck.shells.fish.Popen', return_value=mock_proc):
        aliases = _get_aliases([])
    
    assert aliases == {}


def test_get_aliases_malformed_alias():
    """Test that malformed aliases without separators are skipped"""
    mock_proc = MagicMock()
    mock_proc.stdout.read.return_value = b'alias ll=ls -la\nalias malformed\nalias grep=grep --color'
    
    with patch('thefuck.shells.fish.Popen', return_value=mock_proc):
        aliases = _get_aliases([])
    
    assert 'll' in aliases
    assert aliases['ll'] == 'ls -la'
    assert 'grep' in aliases
    assert aliases['grep'] == 'grep --color'
    assert 'malformed' not in aliases


def test_get_aliases_overridden():
    """Test that overridden aliases are excluded"""
    mock_proc = MagicMock()
    mock_proc.stdout.read.return_value = b'alias ll=ls -la\nalias grep=grep --color=auto'
    
    with patch('thefuck.shells.fish.Popen', return_value=mock_proc):
        aliases = _get_aliases(['ll'])
    
    assert 'll' not in aliases
    assert 'grep' in aliases
    assert aliases['grep'] == 'grep --color=auto'