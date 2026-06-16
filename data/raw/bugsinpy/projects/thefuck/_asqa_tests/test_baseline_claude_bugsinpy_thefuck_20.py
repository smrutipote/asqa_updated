import os
import tempfile
import zipfile
from unittest.mock import Mock, patch
import pytest
from thefuck.rules import dirty_unzip
from thefuck.types import Command


class TestDirtyUnzip:
    def setup_method(self):
        self.temp_dir = tempfile.mkdtemp()
        
    def test_zip_file_with_split_script_attribute(self):
        """Test that _zip_file works with split_script attribute"""
        command = Mock()
        command.split_script = ['unzip', 'test.zip']
        
        result = dirty_unzip._zip_file(command)
        assert result == 'test.zip'
        
    def test_zip_file_with_flags(self):
        """Test that _zip_file works with flags"""
        command = Mock()
        command.split_script = ['unzip', '-v', 'archive.zip']
        
        result = dirty_unzip._zip_file(command)
        assert result == 'archive.zip'
        
    def test_zip_file_without_extension(self):
        """Test that _zip_file works with files without .zip extension"""
        command = Mock()
        command.split_script = ['unzip', 'myarchive']
        
        result = dirty_unzip._zip_file(command)
        assert result == 'myarchive'
        
    def test_match_with_bad_zip(self):
        """Test match function with a bad zip file"""
        with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as f:
            # Create a zip with files that would extract to current directory
            with zipfile.ZipFile(f.name, 'w') as zf:
                zf.writestr('file1.txt', 'content1')
                zf.writestr('file2.txt', 'content2')
            
            command = Mock()
            command.split_script = ['unzip', f.name]
            
            result = dirty_unzip.match(command)
            assert result is True
            
            os.unlink(f.name)
            
    def test_match_with_good_zip(self):
        """Test match function with a good zip file (has directory structure)"""
        with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as f:
            # Create a zip with proper directory structure
            with zipfile.ZipFile(f.name, 'w') as zf:
                zf.writestr('mydir/file1.txt', 'content1')
                zf.writestr('mydir/file2.txt', 'content2')
            
            command = Mock()
            command.split_script = ['unzip', f.name]
            
            result = dirty_unzip.match(command)
            assert result is False
            
            os.unlink(f.name)
            
    def test_get_new_command_with_simple_filename(self):
        """Test get_new_command with simple filename"""
        command = Mock()
        command.script = 'unzip test.zip'
        command.split_script = ['unzip', 'test.zip']
        
        result = dirty_unzip.get_new_command(command)
        assert result == 'unzip test.zip -d test'
        
    def test_get_new_command_with_special_characters(self):
        """Test get_new_command with filename containing special characters"""
        command = Mock()
        command.script = 'unzip "my file with spaces.zip"'
        command.split_script = ['unzip', 'my file with spaces.zip']
        
        result = dirty_unzip.get_new_command(command)
        # The quote function should properly escape the directory name
        expected = 'unzip "my file with spaces.zip" -d "my file with spaces"'
        assert result == expected
        
    def test_get_new_command_with_path_separators(self):
        """Test get_new_command with filename containing path separators"""
        command = Mock()
        command.script = 'unzip path/to/archive.zip'
        command.split_script = ['unzip', 'path/to/archive.zip']
        
        result = dirty_unzip.get_new_command(command)
        expected = 'unzip path/to/archive.zip -d "path/to/archive"'
        assert result == expected
        
    def test_side_effect_creates_directory(self):
        """Test that side_effect creates the target directory"""
        old_cmd = Mock()
        command = Mock()
        command.split_script = ['unzip', 'test.zip']
        
        with patch('os.makedirs') as mock_makedirs:
            dirty_unzip.side_effect(old_cmd, command)
            mock_makedirs.assert_called_once_with('test')
            
    def test_integration_with_real_command_object(self):
        """Test with a more realistic Command object"""
        # This tests the integration assuming Command has both script and split_script
        command_text = 'unzip archive.zip'
        command = Mock()
        command.script = command_text
        command.split_script = command_text.split()
        
        # Test _zip_file
        zip_file = dirty_unzip._zip_file(command)
        assert zip_file == 'archive.zip'
        
        # Test get_new_command
        new_cmd = dirty_unzip.get_new_command(command)
        assert new_cmd == 'unzip archive.zip -d archive'