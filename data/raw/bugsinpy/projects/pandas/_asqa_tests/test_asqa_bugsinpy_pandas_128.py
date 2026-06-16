import pytest
import pandas as pd
import tempfile
import os
from io import StringIO


def test_read_json_encoding_latin1_file():
    """Test that read_json fails when file has latin-1 encoding but utf-8 is forced as default"""
    # Create a JSON file with latin-1 encoding containing special characters
    json_content = '{"name": "José", "city": "São Paulo"}'
    
    with tempfile.NamedTemporaryFile(mode='w', encoding='latin-1', delete=False, suffix='.json') as f:
        f.write(json_content)
        temp_file = f.name
    
    try:
        # This should fail because the file is latin-1 encoded but utf-8 is forced
        df = pd.read_json(temp_file)
        # If we get here, the test should fail because we expected an encoding error
        assert False, "Expected UnicodeDecodeError but read_json succeeded"
    except UnicodeDecodeError:
        # This is the expected behavior - the forced utf-8 encoding should cause an error
        pass
    finally:
        os.unlink(temp_file)


def test_read_json_encoding_cp1252_file():
    """Test that read_json fails when file has cp1252 encoding but utf-8 is forced as default"""
    # Create a JSON file with cp1252 encoding containing Windows-specific characters
    json_content = '{"text": "It's "smart quotes" – not regular ones"}'
    
    with tempfile.NamedTemporaryFile(mode='w', encoding='cp1252', delete=False, suffix='.json') as f:
        f.write(json_content)
        temp_file = f.name
    
    try:
        # This should fail because the file is cp1252 encoded but utf-8 is forced
        df = pd.read_json(temp_file)
        # If we get here, the test should fail because we expected an encoding error
        assert False, "Expected UnicodeDecodeError but read_json succeeded"
    except UnicodeDecodeError:
        # This is the expected behavior - the forced utf-8 encoding should cause an error
        pass
    finally:
        os.unlink(temp_file)


def test_read_json_encoding_explicit_none_should_use_system_default():
    """Test that explicitly passing encoding=None should use system default, not utf-8"""
    # Create a JSON file with latin-1 encoding
    json_content = '{"name": "José"}'
    
    with tempfile.NamedTemporaryFile(mode='w', encoding='latin-1', delete=False, suffix='.json') as f:
        f.write(json_content)
        temp_file = f.name
    
    try:
        # When encoding=None is explicitly passed, it should respect system default
        # not force utf-8, but the bug forces utf-8 anyway
        df = pd.read_json(temp_file, encoding=None)
        # This will likely fail due to the bug forcing utf-8
        assert False, "Expected UnicodeDecodeError due to forced utf-8 encoding"
    except UnicodeDecodeError:
        # The bug causes this error because it forces utf-8 even when None is explicit
        pass
    finally:
        os.unlink(temp_file)


def test_read_json_binary_mode_file_with_bom():
    """Test that read_json fails with files that have BOM when utf-8 is forced"""
    # Create a JSON file with UTF-16 BOM
    json_content = '{"test": "value"}'
    
    with tempfile.NamedTemporaryFile(mode='wb', delete=False, suffix='.json') as f:
        # Write UTF-16 with BOM
        f.write(json_content.encode('utf-16'))
        temp_file = f.name
    
    try:
        # This should fail because the file has UTF-16 BOM but utf-8 is forced
        df = pd.read_json(temp_file)
        assert False, "Expected UnicodeDecodeError but read_json succeeded"
    except UnicodeDecodeError:
        # Expected due to BOM mismatch with forced utf-8
        pass
    finally:
        os.unlink(temp_file)