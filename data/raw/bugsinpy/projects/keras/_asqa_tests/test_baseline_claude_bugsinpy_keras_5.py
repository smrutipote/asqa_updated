import os
import tempfile
import shutil
from unittest.mock import patch
import pytest
from keras.utils.data_utils import get_file


class TestGetFileKERASHOME:
    """Test suite for KERAS_HOME environment variable handling in get_file."""
    
    def setup_method(self):
        """Setup test environment."""
        self.original_keras_home = os.environ.get('KERAS_HOME')
        self.temp_dir = tempfile.mkdtemp()
        
    def teardown_method(self):
        """Cleanup test environment."""
        if self.original_keras_home is not None:
            os.environ['KERAS_HOME'] = self.original_keras_home
        elif 'KERAS_HOME' in os.environ:
            del os.environ['KERAS_HOME']
        
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_keras_home_environment_variable_used(self):
        """Test that KERAS_HOME environment variable is used when set."""
        keras_home_path = os.path.join(self.temp_dir, 'custom_keras')
        os.makedirs(keras_home_path, exist_ok=True)
        os.environ['KERAS_HOME'] = keras_home_path
        
        # Create a dummy file to download
        test_file_content = b"test content"
        test_file_path = os.path.join(self.temp_dir, 'test_file.txt')
        with open(test_file_path, 'wb') as f:
            f.write(test_file_content)
        
        # Mock the download to use our local file
        with patch('keras.utils.data_utils.urlretrieve') as mock_retrieve:
            mock_retrieve.return_value = (test_file_path, None)
            
            result_path = get_file(
                'test_file.txt',
                f'file://{test_file_path}',
                cache_dir=None  # This should trigger KERAS_HOME usage
            )
            
            # Verify the file was cached in KERAS_HOME directory
            expected_path = os.path.join(keras_home_path, 'test_file.txt')
            assert result_path == expected_path
            assert os.path.exists(expected_path)
    
    def test_default_cache_dir_when_keras_home_not_set(self):
        """Test that default ~/.keras is used when KERAS_HOME is not set."""
        # Ensure KERAS_HOME is not set
        if 'KERAS_HOME' in os.environ:
            del os.environ['KERAS_HOME']
        
        # Create a dummy file to download
        test_file_content = b"test content"
        test_file_path = os.path.join(self.temp_dir, 'test_file.txt')
        with open(test_file_path, 'wb') as f:
            f.write(test_file_content)
        
        # Mock the download to use our local file
        with patch('keras.utils.data_utils.urlretrieve') as mock_retrieve:
            mock_retrieve.return_value = (test_file_path, None)
            
            result_path = get_file(
                'test_file.txt',
                f'file://{test_file_path}',
                cache_dir=None  # This should trigger default ~/.keras usage
            )
            
            # Verify the file was cached in default ~/.keras directory
            expected_path = os.path.join(os.path.expanduser('~'), '.keras', 'test_file.txt')
            assert result_path == expected_path
    
    def test_explicit_cache_dir_overrides_keras_home(self):
        """Test that explicit cache_dir parameter overrides KERAS_HOME."""
        keras_home_path = os.path.join(self.temp_dir, 'custom_keras')
        explicit_cache_dir = os.path.join(self.temp_dir, 'explicit_cache')
        
        os.makedirs(keras_home_path, exist_ok=True)
        os.makedirs(explicit_cache_dir, exist_ok=True)
        os.environ['KERAS_HOME'] = keras_home_path
        
        # Create a dummy file to download
        test_file_content = b"test content"
        test_file_path = os.path.join(self.temp_dir, 'test_file.txt')
        with open(test_file_path, 'wb') as f:
            f.write(test_file_content)
        
        # Mock the download to use our local file
        with patch('keras.utils.data_utils.urlretrieve') as mock_retrieve:
            mock_retrieve.return_value = (test_file_path, None)
            
            result_path = get_file(
                'test_file.txt',
                f'file://{test_file_path}',
                cache_dir=explicit_cache_dir  # This should override KERAS_HOME
            )
            
            # Verify the file was cached in explicit cache dir, not KERAS_HOME
            expected_path = os.path.join(explicit_cache_dir, 'test_file.txt')
            assert result_path == expected_path
            assert os.path.exists(expected_path)
            
            # Verify file was NOT cached in KERAS_HOME
            keras_home_file = os.path.join(keras_home_path, 'test_file.txt')
            assert not os.path.exists(keras_home_file)
    
    def test_keras_home_empty_string(self):
        """Test behavior when KERAS_HOME is set to empty string."""
        os.environ['KERAS_HOME'] = ''
        
        # Create a dummy file to download
        test_file_content = b"test content"
        test_file_path = os.path.join(self.temp_dir, 'test_file.txt')
        with open(test_file_path, 'wb') as f:
            f.write(test_file_content)
        
        # Mock the download to use our local file
        with patch('keras.utils.data_utils.urlretrieve') as mock_retrieve:
            mock_retrieve.return_value = (test_file_path, None)
            
            result_path = get_file(
                'test_file.txt',
                f'file://{test_file_path}',
                cache_dir=None
            )
            
            # Should use empty string as cache_dir (current directory)
            expected_path = os.path.join('', 'test_file.txt')
            assert result_path == expected_path