import os
import tempfile
import shutil
import pytest
from unittest import mock

# Import the get_file function from keras.utils.data_utils
from keras.utils.data_utils import get_file

def test_get_file_ignores_keras_home_env(monkeypatch):
    """
    Test that get_file ignores the KERAS_HOME environment variable and always uses ~/.keras
    as the cache_dir when cache_dir is None.
    """

    # Create a temporary directory to act as the fake KERAS_HOME
    temp_keras_home = tempfile.mkdtemp()
    # Create a temporary directory to act as the user's home directory
    temp_home = tempfile.mkdtemp()

    try:
        # Set the KERAS_HOME environment variable to the temp_keras_home
        monkeypatch.setenv('KERAS_HOME', temp_keras_home)
        # Patch expanduser to return temp_home to simulate user's home directory
        original_expanduser = os.path.expanduser
        monkeypatch.setattr(os.path, 'expanduser', lambda path: temp_home if path == '~' else original_expanduser(path))

        # Call get_file with cache_dir=None
        # We use a dummy URL that won't be downloaded, so we mock the download function to avoid network calls
        dummy_url = 'https://example.com/dummyfile.txt'
        fname = 'dummyfile.txt'

        # Patch the internal urlretrieve function used by get_file to avoid network calls
        import urllib.request

        def fake_urlretrieve(url, filename, reporthook=None, data=None):
            # Just create an empty file at filename
            os.makedirs(os.path.dirname(filename), exist_ok=True)
            with open(filename, 'w') as f:
                f.write('dummy content')
            return (filename, None)

        monkeypatch.setattr(urllib.request, 'urlretrieve', fake_urlretrieve)

        # Call get_file with cache_dir=None
        returned_path = get_file(fname, dummy_url, cache_dir=None)

        # The returned path should be inside temp_home/.keras/dummyfile.txt
        expected_cache_dir = os.path.join(temp_home, '.keras')
        expected_path = os.path.join(expected_cache_dir, fname)

        assert returned_path == expected_path, (
            f"Expected path {expected_path}, but got {returned_path}"
        )

        # The file should exist
        assert os.path.exists(returned_path), "The downloaded file does not exist."

        # The KERAS_HOME env var is set to temp_keras_home, but get_file should ignore it
        # So the file should NOT be inside temp_keras_home
        assert not returned_path.startswith(temp_keras_home), (
            "get_file used KERAS_HOME environment variable, but it should ignore it."
        )

    finally:
        shutil.rmtree(temp_keras_home)
        shutil.rmtree(temp_home)