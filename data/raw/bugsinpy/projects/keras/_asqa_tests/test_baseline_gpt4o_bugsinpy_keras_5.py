import os
import tempfile
import shutil
import pytest
from keras.utils import data_utils

# We will test get_file function behavior with KERAS_HOME env variable

def test_get_file_uses_keras_home_env(monkeypatch):
    # Setup a temporary directory to act as KERAS_HOME
    temp_dir = tempfile.mkdtemp()
    monkeypatch.setenv('KERAS_HOME', temp_dir)

    # Call get_file with cache_dir=None, it should use KERAS_HOME
    # We use a dummy URL and fname to avoid actual download
    dummy_url = 'https://example.com/dummyfile'
    dummy_fname = 'dummyfile'

    # Patch _get_file_internal to avoid actual download and just return the path
    # We monkeypatch the internal _get_file function to just return the expected path
    # Because get_file calls _get_file which downloads the file
    # We want to test only the cache_dir resolution logic

    # Save original _get_file
    original_get_file = data_utils.get_file

    def fake_get_file(fname, origin, cache_dir=None, file_hash=None, hash_algorithm='auto', extract=False, archive_format='auto', cache_subdir='datasets', **kwargs):
        # Return the path where file would be downloaded
        return os.path.join(cache_dir, cache_subdir, fname)

    monkeypatch.setattr(data_utils, 'get_file', fake_get_file)

    # Call the patched get_file
    result_path = data_utils.get_file(dummy_fname, dummy_url, cache_dir=None)

    # Check that the path starts with the temp_dir (KERAS_HOME)
    assert result_path.startswith(temp_dir), f"Expected path to start with {temp_dir}, got {result_path}"

    # Cleanup
    shutil.rmtree(temp_dir)


def test_get_file_uses_default_cache_dir(monkeypatch):
    # Remove KERAS_HOME if exists
    monkeypatch.delenv('KERAS_HOME', raising=False)

    # Patch get_file to avoid download
    original_get_file = data_utils.get_file

    def fake_get_file(fname, origin, cache_dir=None, file_hash=None, hash_algorithm='auto', extract=False, archive_format='auto', cache_subdir='datasets', **kwargs):
        return os.path.join(cache_dir, cache_subdir, fname)

    monkeypatch.setattr(data_utils, 'get_file', fake_get_file)

    dummy_url = 'https://example.com/dummyfile'
    dummy_fname = 'dummyfile'

    result_path = data_utils.get_file(dummy_fname, dummy_url, cache_dir=None)

    expected_cache_dir = os.path.join(os.path.expanduser('~'), '.keras')
    assert result_path.startswith(expected_cache_dir), f"Expected path to start with {expected_cache_dir}, got {result_path}"

