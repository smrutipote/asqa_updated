import os
import tempfile
import shutil
import pytest
from unittest.mock import patch
from keras.utils.data_utils import get_file


def test_get_file_keras_home_environment_variable():
    """Test that KERAS_HOME environment variable is respected for cache directory"""
    with tempfile.TemporaryDirectory() as temp_dir:
        keras_home = os.path.join(temp_dir, 'custom_keras')
        os.makedirs(keras_home, exist_ok=True)
        
        with patch.dict(os.environ, {'KERAS_HOME': keras_home}):
            # Create a simple test file to download
            test_file_content = b"test content"
            test_file_path = os.path.join(temp_dir, 'test_file.txt')
            with open(test_file_path, 'wb') as f:
                f.write(test_file_content)
            
            file_url = f"file://{test_file_path}"
            
            # Call get_file without specifying cache_dir
            downloaded_file = get_file('test_file.txt', file_url)
            
            # The file should be downloaded to KERAS_HOME directory
            expected_path = os.path.join(keras_home, 'test_file.txt')
            assert downloaded_file == expected_path
            assert os.path.exists(expected_path)
            
            with open(expected_path, 'rb') as f:
                assert f.read() == test_file_content


def test_get_file_default_cache_dir_when_keras_home_not_set():
    """Test that default ~/.keras directory is used when KERAS_HOME is not set"""
    # Ensure KERAS_HOME is not in environment
    env_without_keras_home = {k: v for k, v in os.environ.items() if k != 'KERAS_HOME'}
    
    with tempfile.TemporaryDirectory() as temp_dir:
        with patch.dict(os.environ, env_without_keras_home, clear=True):
            with patch('os.path.expanduser') as mock_expanduser:
                mock_home = os.path.join(temp_dir, 'mock_home')
                os.makedirs(mock_home, exist_ok=True)
                mock_expanduser.return_value = mock_home
                
                # Create a simple test file to download
                test_file_content = b"test content"
                test_file_path = os.path.join(temp_dir, 'test_file2.txt')
                with open(test_file_path, 'wb') as f:
                    f.write(test_file_content)
                
                file_url = f"file://{test_file_path}"
                
                # Call get_file without specifying cache_dir
                downloaded_file = get_file('test_file2.txt', file_url)
                
                # The file should be downloaded to ~/.keras directory
                expected_path = os.path.join(mock_home, '.keras', 'test_file2.txt')
                assert downloaded_file == expected_path
                assert os.path.exists(expected_path)


def test_get_file_keras_home_empty_string():
    """Test behavior when KERAS_HOME is set to empty string"""
    with tempfile.TemporaryDirectory() as temp_dir:
        with patch.dict(os.environ, {'KERAS_HOME': ''}):
            # Create a simple test file to download
            test_file_content = b"test content"
            test_file_path = os.path.join(temp_dir, 'test_file3.txt')
            with open(test_file_path, 'wb') as f:
                f.write(test_file_content)
            
            file_url = f"file://{test_file_path}"
            
            # This should potentially cause issues since empty string as cache_dir
            # might not be a valid directory path
            try:
                downloaded_file = get_file('test_file3.txt', file_url)
                # If it succeeds, check if the file was created in current directory
                assert os.path.exists(downloaded_file)
            except (OSError, IOError, ValueError):
                # Expected to fail with empty cache_dir
                pass


def test_get_file_keras_home_nonexistent_directory():
    """Test behavior when KERAS_HOME points to non-existent directory"""
    with tempfile.TemporaryDirectory() as temp_dir:
        nonexistent_dir = os.path.join(temp_dir, 'nonexistent', 'keras')
        
        with patch.dict(os.environ, {'KERAS_HOME': nonexistent_dir}):
            # Create a simple test file to download
            test_file_content = b"test content"
            test_file_path = os.path.join(temp_dir, 'test_file4.txt')
            with open(test_file_path, 'wb') as f:
                f.write(test_file_content)
            
            file_url = f"file://{test_file_path}"
            
            # This should create the directory or fail
            downloaded_file = get_file('test_file4.txt', file_url)
            
            # Check if the directory was created and file downloaded
            assert os.path.exists(downloaded_file)
            assert downloaded_file.startswith(nonexistent_dir)