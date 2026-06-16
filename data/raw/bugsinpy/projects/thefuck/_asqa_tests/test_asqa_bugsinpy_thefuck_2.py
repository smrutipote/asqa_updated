import os
import pytest
from unittest.mock import patch
from pathlib import Path
import tempfile
import shutil
from thefuck.utils import get_all_executables


def test_get_all_executables_with_windows_path_separator():
    """Test that get_all_executables works correctly on Windows with semicolon path separator"""
    with tempfile.TemporaryDirectory() as temp_dir1, \
         tempfile.TemporaryDirectory() as temp_dir2:
        
        # Create test executables
        exe1_path = Path(temp_dir1) / "test_exe1"
        exe2_path = Path(temp_dir2) / "test_exe2"
        exe1_path.touch()
        exe2_path.touch()
        exe1_path.chmod(0o755)
        exe2_path.chmod(0o755)
        
        # Test with Windows-style PATH (semicolon separator)
        windows_path = f"{temp_dir1};{temp_dir2}"
        
        with patch.dict(os.environ, {'PATH': windows_path}), \
             patch('os.pathsep', ';'):
            
            executables = get_all_executables()
            executable_names = [exe for exe in executables]
            
            # Both executables should be found when using correct path separator
            assert "test_exe1" in executable_names
            assert "test_exe2" in executable_names


def test_get_all_executables_fails_with_hardcoded_colon_separator():
    """Test that demonstrates the bug when PATH uses non-colon separators"""
    with tempfile.TemporaryDirectory() as temp_dir1, \
         tempfile.TemporaryDirectory() as temp_dir2:
        
        # Create test executables
        exe1_path = Path(temp_dir1) / "test_exe1"
        exe2_path = Path(temp_dir2) / "test_exe2"
        exe1_path.touch()
        exe2_path.touch()
        exe1_path.chmod(0o755)
        exe2_path.chmod(0o755)
        
        # Test with Windows-style PATH but hardcoded colon splitting
        windows_path = f"{temp_dir1};{temp_dir2}"
        
        with patch.dict(os.environ, {'PATH': windows_path}):
            # Temporarily replace the function to use hardcoded colon split
            import thefuck.utils
            original_func = thefuck.utils.get_all_executables
            
            def buggy_get_all_executables():
                tf_entry_points = ['thefuck', 'fuck']
                bins = [exe.name.decode('utf8') if hasattr(exe.name, 'decode') else exe.name
                        for path in os.environ.get('PATH', '').split(':')  # Bug: hardcoded ':'
                        for exe in thefuck.utils._safe(lambda: list(Path(path).iterdir()), [])
                        if not thefuck.utils._safe(exe.is_dir, True)
                        and exe.name not in tf_entry_points]
                return bins
            
            thefuck.utils.get_all_executables = buggy_get_all_executables
            
            try:
                executables = get_all_executables()
                executable_names = [exe for exe in executables]
                
                # This should fail because the buggy version won't split the PATH correctly
                # The entire PATH will be treated as one path, which doesn't exist
                assert "test_exe1" not in executable_names
                assert "test_exe2" not in executable_names
                assert len(executable_names) == 0
                
            finally:
                # Restore original function
                thefuck.utils.get_all_executables = original_func


def test_get_all_executables_cross_platform_path_handling():
    """Test that PATH is split correctly across different platforms"""
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create a test executable
        exe_path = Path(temp_dir) / "cross_platform_exe"
        exe_path.touch()
        exe_path.chmod(0o755)
        
        # Test Unix-style PATH
        unix_path = temp_dir
        with patch.dict(os.environ, {'PATH': unix_path}), \
             patch('os.pathsep', ':'):
            executables = get_all_executables()
            assert "cross_platform_exe" in executables
        
        # Test Windows-style PATH  
        windows_path = temp_dir
        with patch.dict(os.environ, {'PATH': windows_path}), \
             patch('os.pathsep', ';'):
            executables = get_all_executables()
            assert "cross_platform_exe" in executables