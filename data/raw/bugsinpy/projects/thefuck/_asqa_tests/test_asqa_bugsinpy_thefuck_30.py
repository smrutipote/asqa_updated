import os
import tempfile
import pytest
from unittest.mock import Mock
from thefuck.rules.fix_file import match, get_new_command


def test_match_with_nonexistent_file():
    """Test that match returns False when file doesn't exist"""
    # Set up environment with EDITOR
    os.environ['EDITOR'] = 'vim'
    
    # Create a mock command with stderr containing a non-existent file
    command = Mock()
    command.stderr = "vim: can't open file '/nonexistent/path/file.txt'"
    
    settings = {}
    
    # This should return False because the file doesn't exist
    result = match(command, settings)
    assert result is False


def test_match_with_existing_file():
    """Test that match returns True when file exists"""
    # Set up environment with EDITOR
    os.environ['EDITOR'] = 'vim'
    
    # Create a temporary file
    with tempfile.NamedTemporaryFile(delete=False) as temp_file:
        temp_path = temp_file.name
    
    try:
        # Create a mock command with stderr containing the existing file
        command = Mock()
        command.stderr = f"vim: can't open file '{temp_path}'"
        
        settings = {}
        
        # This should return True because the file exists
        result = match(command, settings)
        assert result is True
    finally:
        # Clean up
        os.unlink(temp_path)


def test_match_without_editor_env():
    """Test that match returns False when EDITOR is not set"""
    # Remove EDITOR from environment if it exists
    if 'EDITOR' in os.environ:
        del os.environ['EDITOR']
    
    command = Mock()
    command.stderr = "vim: can't open file '/some/file.txt'"
    
    settings = {}
    
    result = match(command, settings)
    assert result is False


def test_match_with_no_file_match():
    """Test that match returns False when stderr doesn't contain file pattern"""
    os.environ['EDITOR'] = 'vim'
    
    command = Mock()
    command.stderr = "some other error message"
    
    settings = {}
    
    result = match(command, settings)
    assert result is False