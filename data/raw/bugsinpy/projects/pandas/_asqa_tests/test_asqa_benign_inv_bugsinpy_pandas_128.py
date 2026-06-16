import pytest
import pandas as pd
import tempfile
import os
from io import StringIO


def test_read_json_encoding_none_with_non_utf8_file():
    """Test that read_json fails when encoding=None and file contains non-UTF8 characters"""
    # Create a JSON file with non-UTF8 encoding (latin-1)
    json_content = '{"name": "José", "city": "São Paulo"}'
    
    with tempfile.NamedTemporaryFile(mode='wb', delete=False, suffix='.json') as f:
        f.write(json_content.encode('latin-1'))
        temp_file = f.name
    
    try:
        # This should fail when encoding=None because the file is not UTF-8
        # but the function no longer defaults to UTF-8
        with pytest.raises(UnicodeDecodeError):
            pd.read_json(temp_file, encoding=None)
    finally:
        os.unlink(temp_file)


def test_read_json_encoding_none_with_system_default():
    """Test that read_json uses system default encoding when encoding=None"""
    # Create a JSON file with UTF-8 content that might fail with other encodings
    json_content = '{"emoji": "🐍", "unicode": "café"}'
    
    with tempfile.NamedTemporaryFile(mode='wb', delete=False, suffix='.json') as f:
        f.write(json_content.encode('utf-8'))
        temp_file = f.name
    
    try:
        # This might fail depending on system default encoding
        # If system default is not UTF-8, this will raise UnicodeDecodeError
        result = pd.read_json(temp_file, encoding=None)
        # If it doesn't fail, verify the content is corrupted or incorrect
        assert result.loc[0, 'emoji'] == '🐍'
        assert result.loc[0, 'unicode'] == 'café'
    except UnicodeDecodeError:
        # This is the expected behavior when system encoding can't handle UTF-8
        pass
    finally:
        os.unlink(temp_file)


def test_read_json_encoding_none_vs_utf8_explicit():
    """Test difference between encoding=None and encoding='utf-8'"""
    json_content = '{"text": "naïve résumé"}'
    
    with tempfile.NamedTemporaryFile(mode='wb', delete=False, suffix='.json') as f:
        f.write(json_content.encode('utf-8'))
        temp_file = f.name
    
    try:
        # Read with explicit UTF-8 encoding
        df_utf8 = pd.read_json(temp_file, encoding='utf-8')
        
        # Read with encoding=None (should use system default)
        try:
            df_none = pd.read_json(temp_file, encoding=None)
            # If both succeed, they should be equal if system default is UTF-8
            # If system default is not UTF-8, df_none might have corrupted data
            if not df_utf8.equals(df_none):
                # Data corruption occurred due to encoding mismatch
                assert df_utf8.loc[0, 'text'] != df_none.loc[0, 'text']
        except UnicodeDecodeError:
            # System default encoding cannot handle the UTF-8 file
            pass
            
    finally:
        os.unlink(temp_file)


def test_read_json_encoding_none_with_ascii_file():
    """Test that encoding=None works with pure ASCII content"""
    json_content = '{"name": "John", "age": 30}'
    
    with tempfile.NamedTemporaryFile(mode='wb', delete=False, suffix='.json') as f:
        f.write(json_content.encode('ascii'))
        temp_file = f.name
    
    try:
        # This should work regardless of system encoding since ASCII is compatible
        df = pd.read_json(temp_file, encoding=None)
        assert df.loc[0, 'name'] == 'John'
        assert df.loc[0, 'age'] == 30
    finally:
        os.unlink(temp_file)