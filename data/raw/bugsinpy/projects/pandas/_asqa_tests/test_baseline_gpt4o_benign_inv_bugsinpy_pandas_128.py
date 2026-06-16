import io
import pandas as pd
import pytest

def test_read_json_default_encoding():
    # JSON string with unicode characters
    json_data = '{"a": ["\u03b1", "\u03b2"]}'  # Greek letters alpha and beta
    # Use a BytesIO buffer to simulate a file with utf-8 encoding
    buffer = io.BytesIO(json_data.encode('utf-8'))
    # read_json should decode using utf-8 by default
    df = pd.read_json(buffer)
    assert df.loc[0, 'a'] == '\u03b1' or df.loc[0, 'a'] == 'α'

@pytest.mark.parametrize("encoding", [None, 'utf-8', 'utf-16'])
def test_read_json_encoding_parameter(encoding):
    json_data = '{"a": [1, 2, 3]}'
    if encoding is None:
        # simulate file-like object without encoding specified
        buffer = io.BytesIO(json_data.encode('utf-8'))
        df = pd.read_json(buffer)
    else:
        buffer = io.BytesIO(json_data.encode(encoding))
        df = pd.read_json(buffer, encoding=encoding)
    assert list(df['a']) == [1, 2, 3]

# The tests above will fail or raise an error if encoding is not set to utf-8 by default when None is passed.
