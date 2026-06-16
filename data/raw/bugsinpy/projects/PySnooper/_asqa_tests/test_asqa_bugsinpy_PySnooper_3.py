import tempfile
import os
import pytest
from pysnooper.pysnooper import get_write_function


def test_get_write_function_with_pathlike_object():
    """Test that get_write_function works correctly with pathlib.Path objects"""
    import pathlib
    
    # Create a temporary file path as a pathlib.Path object
    with tempfile.NamedTemporaryFile(mode='w', delete=False) as temp_file:
        temp_path = pathlib.Path(temp_file.name)
    
    try:
        # Get the write function for the pathlib.Path object
        write_func = get_write_function(temp_path)
        
        # Write some test content
        test_content = "test line 1\n"
        write_func(test_content)
        
        # Verify the content was written to the correct file
        with open(temp_path, 'r') as f:
            actual_content = f.read()
        
        assert actual_content == test_content, f"Expected '{test_content}' but got '{actual_content}'"
        
    finally:
        # Clean up
        if temp_path.exists():
            temp_path.unlink()


def test_get_write_function_with_string_path():
    """Test that get_write_function works correctly with string paths"""
    
    # Create a temporary file path as a string
    with tempfile.NamedTemporaryFile(mode='w', delete=False) as temp_file:
        temp_path_str = temp_file.name
    
    try:
        # Get the write function for the string path
        write_func = get_write_function(temp_path_str)
        
        # Write some test content
        test_content = "test line 1\n"
        write_func(test_content)
        
        # Verify the content was written to the correct file
        with open(temp_path_str, 'r') as f:
            actual_content = f.read()
        
        assert actual_content == test_content, f"Expected '{test_content}' but got '{actual_content}'"
        
    finally:
        # Clean up
        if os.path.exists(temp_path_str):
            os.unlink(temp_path_str)


def test_get_write_function_multiple_writes():
    """Test that multiple writes append correctly to the same file"""
    import pathlib
    
    # Create a temporary file path as a pathlib.Path object
    with tempfile.NamedTemporaryFile(mode='w', delete=False) as temp_file:
        temp_path = pathlib.Path(temp_file.name)
    
    try:
        # Get the write function for the pathlib.Path object
        write_func = get_write_function(temp_path)
        
        # Write multiple lines
        write_func("line 1\n")
        write_func("line 2\n")
        write_func("line 3\n")
        
        # Verify all content was written and appended correctly
        with open(temp_path, 'r') as f:
            actual_content = f.read()
        
        expected_content = "line 1\nline 2\nline 3\n"
        assert actual_content == expected_content, f"Expected '{expected_content}' but got '{actual_content}'"
        
    finally:
        # Clean up
        if temp_path.exists():
            temp_path.unlink()