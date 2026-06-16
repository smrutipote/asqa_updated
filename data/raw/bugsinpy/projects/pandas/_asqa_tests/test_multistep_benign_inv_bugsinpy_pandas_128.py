import io
import json
import pytest
import pandas as pd
from pandas.io.json._json import read_json


def test_read_json_without_encoding_utf8_default(tmp_path):
    # Create a JSON file with UTF-8 encoded content including non-ASCII characters
    data = {"name": "café", "value": 123}
    json_str = json.dumps(data, ensure_ascii=False)
    file_path = tmp_path / "test_utf8.json"
    # Write the JSON string to file with UTF-8 encoding explicitly
    file_path.write_text(json_str, encoding="utf-8")

    # Read JSON without specifying encoding
    # read_json should succeed reading UTF-8 JSON without specifying encoding
    result = read_json(file_path)
    assert result["name"][0] == "café"
    assert result["value"][0] == 123


def test_read_json_without_encoding_non_utf8(tmp_path):
    # Create a JSON file encoded in latin-1 with special characters
    data = {"name": "café", "value": 123}
    json_str = json.dumps(data, ensure_ascii=False)
    file_path = tmp_path / "test_latin1.json"
    # Write the JSON string to file with latin-1 encoding
    file_path.write_text(json_str, encoding="latin-1")

    # Reading without specifying encoding should fail or produce incorrect results
    # because the file is not UTF-8 encoded and read_json no longer defaults to utf-8
    with pytest.raises(UnicodeDecodeError):
        read_json(file_path)


def test_read_json_with_explicit_encoding(tmp_path):
    # Create a JSON file encoded in latin-1 with special characters
    data = {"name": "café", "value": 123}
    json_str = json.dumps(data, ensure_ascii=False)
    file_path = tmp_path / "test_latin1_explicit.json"
    # Write the JSON string to file with latin-1 encoding
    file_path.write_text(json_str, encoding="latin-1")

    # Reading with explicit encoding should succeed
    result = read_json(file_path, encoding="latin-1")
    assert result["name"][0] == "café"
    assert result["value"][0] == 123


def test_read_json_from_buffer_without_encoding():
    # Create a JSON string with UTF-8 characters
    data = {"name": "café", "value": 123}
    json_str = json.dumps(data, ensure_ascii=False)
    # Create a BytesIO buffer with UTF-8 encoded JSON string
    buffer = io.BytesIO(json_str.encode("utf-8"))

    # read_json should read from buffer without specifying encoding and succeed
    result = read_json(buffer)
    assert result["name"][0] == "café"
    assert result["value"][0] == 123


def test_read_json_from_buffer_with_wrong_encoding():
    # Create a JSON string with UTF-8 characters
    data = {"name": "café", "value": 123}
    json_str = json.dumps(data, ensure_ascii=False)
    # Create a BytesIO buffer with latin-1 encoded JSON string
    buffer = io.BytesIO(json_str.encode("latin-1"))

    # read_json without encoding should fail due to wrong encoding
    with pytest.raises(UnicodeDecodeError):
        read_json(buffer)


if __name__ == "__main__":
    pytest.main([__file__])