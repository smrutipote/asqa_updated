import numpy as np
import pytest
from keras.applications import imagenet_utils
from keras import backend as K

def test_preprocess_numpy_input_dtype_and_values():
    # Create a sample input array of integers
    x = np.array([[0, 127, 255]], dtype=np.uint8)
    data_format = 'channels_last'
    mode = 'tf'

    # Call the preprocessing function
    result = imagenet_utils._preprocess_numpy_input(x, data_format, mode)

    # Check that the output dtype matches K.floatx()
    assert result.dtype == np.dtype(K.floatx()), f"Expected dtype {K.floatx()}, got {result.dtype}"

    # Check the values are correctly scaled and shifted
    # For mode 'tf': x = x / 127.5 - 1
    expected = x.astype(K.floatx()) / 127.5 - 1
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)

if __name__ == '__main__':
    pytest.main([__file__])
