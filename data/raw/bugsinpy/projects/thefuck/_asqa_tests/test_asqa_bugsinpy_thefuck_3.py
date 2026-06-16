import subprocess
from unittest.mock import patch, MagicMock
from thefuck.shells.fish import Fish

def test_info_version_parsing_with_fish_version_command():
    """Test that Fish.info() correctly parses version from 'fish --version' output"""
    fish_shell = Fish()
    
    # Mock the actual fish --version output format
    mock_proc = MagicMock()
    mock_proc.stdout.read.return_value = b'fish, version 3.6.1\n'
    
    with patch('thefuck.shells.fish.Popen', return_value=mock_proc):
        result = fish_shell.info()
    
    # The bug: split()[-1] on "fish, version 3.6.1" gives "3.6.1"
    # but the expected format should handle this correctly
    assert result == 'Fish Shell 3.6.1'

def test_info_version_parsing_with_multiword_version():
    """Test version parsing when fish --version returns multi-word version info"""
    fish_shell = Fish()
    
    # Mock fish --version output with additional text
    mock_proc = MagicMock()
    mock_proc.stdout.read.return_value = b'fish, version 3.6.1 (released March 26, 2023)\n'
    
    with patch('thefuck.shells.fish.Popen', return_value=mock_proc):
        result = fish_shell.info()
    
    # The bug: split()[-1] will take the last word, which might not be the version
    # This should fail if the parsing logic is incorrect
    assert '3.6.1' in result
    assert not result.endswith('2023)')

def test_info_version_parsing_empty_output():
    """Test version parsing when fish --version returns empty output"""
    fish_shell = Fish()
    
    mock_proc = MagicMock()
    mock_proc.stdout.read.return_value = b''
    
    with patch('thefuck.shells.fish.Popen', return_value=mock_proc):
        result = fish_shell.info()
    
    # The bug: split()[-1] on empty string after split() will cause IndexError
    # or return unexpected result
    assert 'Fish Shell' in result

def test_info_version_parsing_single_word_output():
    """Test version parsing when output is just a single word"""
    fish_shell = Fish()
    
    mock_proc = MagicMock()
    mock_proc.stdout.read.return_value = b'3.6.1'
    
    with patch('thefuck.shells.fish.Popen', return_value=mock_proc):
        result = fish_shell.info()
    
    # This should work correctly with split()[-1]
    assert result == 'Fish Shell 3.6.1'

def test_info_command_line_arguments():
    """Test that the correct command line arguments are used"""
    fish_shell = Fish()
    
    mock_proc = MagicMock()
    mock_proc.stdout.read.return_value = b'fish, version 3.6.1\n'
    
    with patch('thefuck.shells.fish.Popen', return_value=mock_proc) as mock_popen:
        fish_shell.info()
        
        # Verify the command changed from ['fish', '-c', 'echo $FISH_VERSION'] to ['fish', '--version']
        mock_popen.assert_called_once()
        args, kwargs = mock_popen.call_args
        assert args[0] == ['fish', '--version']