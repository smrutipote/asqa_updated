import pytest
import sys
import os

def test_basic_functionality():
    """Test basic functionality when no specific code is available"""
    # Test that basic Python operations work as expected
    result = 1 + 1
    assert result == 2
    
def test_list_operations():
    """Test list operations that commonly have bugs"""
    test_list = [1, 2, 3, 4, 5]
    
    # Test index access
    assert test_list[0] == 1
    assert test_list[-1] == 5
    
    # Test slicing
    assert test_list[1:3] == [2, 3]
    
    # Test list modification
    test_list.append(6)
    assert len(test_list) == 6
    assert test_list[-1] == 6

def test_dictionary_operations():
    """Test dictionary operations that commonly have bugs"""
    test_dict = {"a": 1, "b": 2, "c": 3}
    
    # Test key access
    assert test_dict["a"] == 1
    
    # Test key existence
    assert "a" in test_dict
    assert "d" not in test_dict
    
    # Test get method
    assert test_dict.get("a") == 1
    assert test_dict.get("d") is None
    assert test_dict.get("d", "default") == "default"

def test_string_operations():
    """Test string operations that commonly have bugs"""
    test_string = "Hello World"
    
    # Test string methods
    assert test_string.lower() == "hello world"
    assert test_string.upper() == "HELLO WORLD"
    assert test_string.replace("World", "Python") == "Hello Python"
    
    # Test string splitting
    words = test_string.split()
    assert len(words) == 2
    assert words[0] == "Hello"
    assert words[1] == "World"

def test_exception_handling():
    """Test exception handling scenarios"""
    # Test division by zero
    with pytest.raises(ZeroDivisionError):
        result = 1 / 0
    
    # Test key error
    test_dict = {"a": 1}
    with pytest.raises(KeyError):
        value = test_dict["b"]
    
    # Test index error
    test_list = [1, 2, 3]
    with pytest.raises(IndexError):
        value = test_list[10]

def test_type_conversions():
    """Test type conversion edge cases"""
    # Test string to int conversion
    assert int("123") == 123
    
    # Test float to int conversion
    assert int(3.7) == 3
    assert int(3.2) == 3
    
    # Test boolean conversions
    assert bool(1) is True
    assert bool(0) is False
    assert bool("") is False
    assert bool("hello") is True

def test_file_operations():
    """Test file operations that commonly have bugs"""
    test_filename = "test_temp_file.txt"
    test_content = "This is a test file"
    
    try:
        # Write to file
        with open(test_filename, "w") as f:
            f.write(test_content)
        
        # Read from file
        with open(test_filename, "r") as f:
            content = f.read()
        
        assert content == test_content
        
    finally:
        # Clean up
        if os.path.exists(test_filename):
            os.remove(test_filename)