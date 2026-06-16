import os
import tempfile
import shutil
from keras.utils import data_utils

def test_get_file_cache_dir_env_var(monkeypatch):
    # Setup a temporary directory to act as KERAS_HOME
    temp_dir = tempfile.mkdtemp()
    try:
        # Set KERAS_HOME environment variable
        monkeypatch.setenv('KERAS_HOME', temp_dir)

        # Call get_file with cache_dir=None
        # It should use the KERAS_HOME environment variable
        result_path = data_utils.get_file('dummy_file.txt', cache_dir=None)

        # The returned path should start with the temp_dir
        assert result_path.startswith(temp_dir), \
            f"Expected cache_dir to be {temp_dir}, but got {result_path}"

    finally:
        shutil.rmtree(temp_dir)


def test_get_file_cache_dir_default(monkeypatch):
    # Remove KERAS_HOME if exists
    monkeypatch.delenv('KERAS_HOME', raising=False)

    # Call get_file with cache_dir=None
    result_path = data_utils.get_file('dummy_file.txt', cache_dir=None)

    # The returned path should start with ~/.keras
    expected_dir = os.path.join(os.path.expanduser('~'), '.keras')
    assert result_path.startswith(expected_dir), \
        f"Expected cache_dir to be {expected_dir}, but got {result_path}"


if __name__ == '__main__':
    import pytest
    pytest.main([__file__])
