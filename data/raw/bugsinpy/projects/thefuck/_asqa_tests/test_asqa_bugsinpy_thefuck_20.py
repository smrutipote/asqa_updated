import os
import tempfile
import zipfile
from unittest.mock import Mock
from thefuck.rules.dirty_unzip import match, get_new_command, side_effect, _is_bad_zip, _zip_file


def test_zip_file_with_split_script_attribute():
    """Test that _zip_file uses split_script attribute instead of script.split()"""
    command = Mock()
    command.split_script = ['unzip', 'test.zip']
    
    result = _zip_file(command)
    assert result == 'test.zip'


def test_zip_file_with_flags():
    """Test _zip_file handles flags correctly with split_script"""
    command = Mock()
    command.split_script = ['unzip', '-v', 'archive.zip', 'file1.txt']
    
    result = _zip_file(command)
    assert result == 'archive.zip'


def test_zip_file_no_zip_extension():
    """Test _zip_file when no .zip file is found"""
    command = Mock()
    command.split_script = ['unzip', '-l', 'somefile.txt']
    
    result = _zip_file(command)
    assert result is None


def test_get_new_command_quotes_directory_name():
    """Test that get_new_command properly quotes directory names with spaces"""
    command = Mock()
    command.script = 'unzip "my archive.zip"'
    command.split_script = ['unzip', 'my archive.zip']
    
    result = get_new_command(command)
    # The directory name should be quoted since it contains spaces
    assert result == 'unzip "my archive.zip" -d "my archive"'


def test_get_new_command_with_special_characters():
    """Test get_new_command with filenames containing special characters"""
    command = Mock()
    command.script = 'unzip test&file.zip'
    command.split_script = ['unzip', 'test&file.zip']
    
    result = get_new_command(command)
    # Should quote the directory name to handle special characters
    assert 'test&file' in result
    assert '-d' in result


def test_match_with_dirty_zip():
    """Test match function with a zip file that creates files in current directory"""
    with tempfile.TemporaryDirectory() as temp_dir:
        zip_path = os.path.join(temp_dir, 'dirty.zip')
        
        # Create a zip file with files that would extract to current directory
        with zipfile.ZipFile(zip_path, 'w') as zf:
            zf.writestr('file1.txt', 'content1')
            zf.writestr('file2.txt', 'content2')
        
        command = Mock()
        command.split_script = ['unzip', zip_path]
        
        result = match(command)
        assert result is True


def test_match_with_clean_zip():
    """Test match function with a zip file that has proper directory structure"""
    with tempfile.TemporaryDirectory() as temp_dir:
        zip_path = os.path.join(temp_dir, 'clean.zip')
        
        # Create a zip file with files in a subdirectory
        with zipfile.ZipFile(zip_path, 'w') as zf:
            zf.writestr('subdir/file1.txt', 'content1')
            zf.writestr('subdir/file2.txt', 'content2')
        
        command = Mock()
        command.split_script = ['unzip', zip_path]
        
        result = match(command)
        assert result is False


def test_is_bad_zip_with_root_files():
    """Test _is_bad_zip correctly identifies zips with files in root"""
    with tempfile.TemporaryDirectory() as temp_dir:
        zip_path = os.path.join(temp_dir, 'bad.zip')
        
        with zipfile.ZipFile(zip_path, 'w') as zf:
            zf.writestr('root_file.txt', 'content')
            zf.writestr('dir/nested_file.txt', 'content')
        
        result = _is_bad_zip(zip_path)
        assert result is True


def test_side_effect_creates_directory():
    """Test that side_effect creates the target directory"""
    with tempfile.TemporaryDirectory() as temp_dir:
        old_cmd = Mock()
        command = Mock()
        command.split_script = ['unzip', 'test.zip']
        
        # Change to temp directory for test
        original_cwd = os.getcwd()
        try:
            os.chdir(temp_dir)
            side_effect(old_cmd, command)
            
            # Check that 'test' directory was created
            assert os.path.exists('test')
            assert os.path.isdir('test')
        finally:
            os.chdir(original_cwd)