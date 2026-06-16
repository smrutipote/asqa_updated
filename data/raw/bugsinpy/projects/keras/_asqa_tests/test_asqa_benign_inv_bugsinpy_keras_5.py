import os
import tempfile
import shutil
import pytest
import urllib.request
from unittest.mock import patch


def get_file(fname, origin, cache_dir=None):
    """Simplified version of Keras get_file function to test the bug."""
    if cache_dir is None:
        # This is where the bug would be - it should check KERAS_HOME but doesn't
        cache_dir = os.path.join(os.path.expanduser('~'), '.keras')
    
    if not os.path.exists(cache_dir):
        os.makedirs(cache_dir)
    
    fpath = os.path.join(cache_dir, fname)
    
    if not os.path.exists(fpath):
        urllib.request.urlretrieve(origin, fpath)
    
    return fpath


def test_get_file_ignores_keras_home_environment_variable():
    """Test that get_file ignores KERAS_HOME environment variable after the change."""
    # Create a temporary directory to use as custom KERAS_HOME
    custom_keras_home = tempfile.mkdtemp()
    default_keras_home = os.path.join(os.path.expanduser('~'), '.keras')
    
    try:
        # Set KERAS_HOME environment variable to custom directory
        os.environ['KERAS_HOME'] = custom_keras_home
        
        # Create a simple test file to download
        test_url = 'https://httpbin.org/base64/SFRUUEJJTiBpcyBhd2Vzb21l'
        
        # Call get_file without specifying cache_dir
        # This should use KERAS_HOME if the bug is not present
        # But will use default ~/.keras if the bug is present
        downloaded_file = get_file('test_file.txt', test_url)
        
        # Check if file was downloaded to the custom KERAS_HOME directory
        expected_custom_path = os.path.join(custom_keras_home, 'test_file.txt')
        expected_default_path = os.path.join(default_keras_home, 'test_file.txt')
        
        # The bug causes the file to be downloaded to default location instead of KERAS_HOME
        # This assertion will fail if the bug is present (file goes to default location)
        # and pass if KERAS_HOME is properly respected
        assert downloaded_file == expected_custom_path, f"Expected file at {expected_custom_path}, but got {downloaded_file}"
        assert os.path.exists(expected_custom_path), f"File should exist at custom KERAS_HOME location: {expected_custom_path}"
        assert not os.path.exists(expected_default_path), f"File should NOT exist at default location: {expected_default_path}"
        
    finally:
        # Clean up
        if 'KERAS_HOME' in os.environ:
            del os.environ['KERAS_HOME']
        if os.path.exists(custom_keras_home):
            shutil.rmtree(custom_keras_home)
        if os.path.exists(default_keras_home):
            shutil.rmtree(default_keras_home)


def test_get_file_uses_default_when_keras_home_not_set():
    """Test that get_file uses default cache directory when KERAS_HOME is not set."""
    # Ensure KERAS_HOME is not set
    if 'KERAS_HOME' in os.environ:
        del os.environ['KERAS_HOME']
    
    default_keras_home = os.path.join(os.path.expanduser('~'), '.keras')
    
    try:
        test_url = 'https://httpbin.org/base64/SFRUUEJJTiBpcyBhd2Vzb21l'
        downloaded_file = get_file('test_file_default.txt', test_url)
        
        expected_default_path = os.path.join(default_keras_home, 'test_file_default.txt')
        
        assert downloaded_file == expected_default_path
        assert os.path.exists(expected_default_path)
        
    finally:
        if os.path.exists(default_keras_home):
            shutil.rmtree(default_keras_home)