import os
import tempfile
import shutil
from unittest.mock import patch
import pytest
from keras.utils.data_utils import get_file


class TestGetFileKERASHOME:
    """Test suite for get_file function's KERAS_HOME environment variable handling."""
    
    def setup_method(self):
        """Setup test environment."""
        self.temp_dir = tempfile.mkdtemp()
        self.original_keras_home = os.environ.get('KERAS_HOME')
        
    def teardown_method(self):
        """Cleanup test environment."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
        # Restore original KERAS_HOME
        if self.original_keras_home is not None:
            os.environ['KERAS_HOME'] = self.original_keras_home
        elif 'KERAS_HOME' in os.environ:
            del os.environ['KERAS_HOME']
    
    def test_keras_home_environment_variable_respected(self):
        """Test that KERAS_HOME environment variable is used when set."""
        custom_keras_home = os.path.join(self.temp_dir, 'custom_keras')
        os.makedirs(custom_keras_home, exist_ok=True)
        
        # Set KERAS_HOME environment variable
        os.environ['KERAS_HOME'] = custom_keras_home
        
        # Create a dummy file to download
        test_file_content = b'test content'
        test_file_path = os.path.join(self.temp_dir, 'test_file.txt')
        with open(test_file_path, 'wb') as f:
            f.write(test_file_content)
        
        # Mock urllib.request.urlretrieve to avoid actual download
        with patch('keras.utils.data_utils.urlretrieve') as mock_urlretrieve:
            mock_urlretrieve.return_value = (test_file_path, None)
            
            # Call get_file without specifying cache_dir
            result_path = get_file(
                fname='test_file.txt',
                origin=f'file://{test_file_path}',
                cache_dir=None  # This should use KERAS_HOME
            )
            
            # The file should be cached in the KERAS_HOME directory
            expected_cache_path = os.path.join(custom_keras_home, 'test_file.txt')
            assert result_path == expected_cache_path, f"Expected {expected_cache_path}, got {result_path}"
    
    def test_default_cache_dir_when_keras_home_not_set(self):
        """Test that default ~/.keras is used when KERAS_HOME is not set."""
        # Ensure KERAS_HOME is not set
        if 'KERAS_HOME' in os.environ:
            del os.environ['KERAS_HOME']
        
        # Create a dummy file to download
        test_file_content = b'test content'
        test_file_path = os.path.join(self.temp_dir, 'test_file.txt')
        with open(test_file_path, 'wb') as f:
            f.write(test_file_content)
        
        # Mock urllib.request.urlretrieve to avoid actual download
        with patch('keras.utils.data_utils.urlretrieve') as mock_urlretrieve:
            mock_urlretrieve.return_value = (test_file_path, None)
            
            # Call get_file without specifying cache_dir
            result_path = get_file(
                fname='test_file.txt',
                origin=f'file://{test_file_path}',
                cache_dir=None  # This should use default ~/.keras
            )
            
            # The file should be cached in the default ~/.keras directory
            expected_cache_path = os.path.join(os.path.expanduser('~'), '.keras', 'test_file.txt')
            assert result_path == expected_cache_path, f"Expected {expected_cache_path}, got {result_path}"
    
    def test_explicit_cache_dir_overrides_keras_home(self):
        """Test that explicitly provided cache_dir overrides KERAS_HOME."""
        custom_keras_home = os.path.join(self.temp_dir, 'custom_keras')
        explicit_cache_dir = os.path.join(self.temp_dir, 'explicit_cache')
        
        os.makedirs(custom_keras_home, exist_ok=True)
        os.makedirs(explicit_cache_dir, exist_ok=True)
        
        # Set KERAS_HOME environment variable
        os.environ['KERAS_HOME'] = custom_keras_home
        
        # Create a dummy file to download
        test_file_content = b'test content'
        test_file_path = os.path.join(self.temp_dir, 'test_file.txt')
        with open(test_file_path, 'wb') as f:
            f.write(test_file_content)
        
        # Mock urllib.request.urlretrieve to avoid actual download
        with patch('keras.utils.data_utils.urlretrieve') as mock_urlretrieve:
            mock_urlretrieve.return_value = (test_file_path, None)
            
            # Call get_file with explicit cache_dir
            result_path = get_file(
                fname='test_file.txt',
                origin=f'file://{test_file_path}',
                cache_dir=explicit_cache_dir  # This should override KERAS_HOME
            )
            
            # The file should be cached in the explicit cache directory
            expected_cache_path = os.path.join(explicit_cache_dir, 'test_file.txt')
            assert result_path == expected_cache_path, f"Expected {expected_cache_path}, got {result_path}"


if __name__ == '__main__':
    pytest.main([__file__])