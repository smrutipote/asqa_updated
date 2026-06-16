import pytest
import tempfile
import os
import shelve
from unittest.mock import patch, MagicMock
from thefuck.utils import cache


def test_cache_shelve_not_properly_closed():
    """Test that shelve.open is properly closed when an exception occurs"""
    
    # Create a mock shelve object that tracks if close() was called
    mock_shelve = MagicMock()
    mock_shelve.__enter__ = MagicMock(return_value=mock_shelve)
    mock_shelve.__exit__ = MagicMock(return_value=None)
    mock_shelve.get.side_effect = Exception("Database error")
    
    # Track if close was called on the shelve object
    close_called = []
    original_close = mock_shelve.close
    
    def track_close():
        close_called.append(True)
        return original_close()
    
    mock_shelve.close = track_close
    
    @cache('test_file.py')
    def test_function():
        return "test_result"
    
    # Create a temporary file to satisfy the depends_on requirement
    with tempfile.NamedTemporaryFile(suffix='.py', delete=False) as f:
        test_file = f.name
    
    try:
        with patch('shelve.open', return_value=mock_shelve):
            with patch('thefuck.utils._get_mtime', return_value='123'):
                # This should raise an exception from the mock
                with pytest.raises(Exception, match="Database error"):
                    test_function()
        
        # Without the contextlib.closing fix, close() might not be called
        # when an exception occurs in the shelve operations
        assert len(close_called) > 0, "shelve.close() was not called when exception occurred"
        
    finally:
        os.unlink(test_file)


def test_cache_shelve_resource_leak():
    """Test for potential resource leak when shelve operations fail"""
    
    # Mock shelve.open to return an object that doesn't support context manager
    mock_shelve_obj = MagicMock()
    mock_shelve_obj.get.return_value = {}
    mock_shelve_obj.__setitem__ = MagicMock(side_effect=Exception("Write error"))
    
    # Remove context manager methods to simulate old shelve behavior
    del mock_shelve_obj.__enter__
    del mock_shelve_obj.__exit__
    
    @cache('test_file.py')
    def test_function():
        return "test_result"
    
    with tempfile.NamedTemporaryFile(suffix='.py', delete=False) as f:
        test_file = f.name
    
    try:
        with patch('shelve.open', return_value=mock_shelve_obj):
            with patch('thefuck.utils._get_mtime', return_value='123'):
                # This should fail when trying to write to cache
                with pytest.raises(Exception, match="Write error"):
                    test_function()
        
        # Verify close was called even after the exception
        mock_shelve_obj.close.assert_called_once()
        
    finally:
        os.unlink(test_file)