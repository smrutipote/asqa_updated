import numpy as np
import keras.backend as K
from keras.applications.imagenet_utils import _preprocess_numpy_input
import pytest


def test_preprocess_numpy_input_dtype_conversion():
    """Test that _preprocess_numpy_input properly handles dtype conversion."""
    # Test with integer input
    x_int = np.array([[[100, 150, 200]]], dtype=np.uint8)
    
    # Test 'tf' mode
    result_tf = _preprocess_numpy_input(x_int, 'channels_last', 'tf')
    
    # Should be converted to float and normalized to [-1, 1] range
    expected_tf = (x_int.astype(K.floatx()) / 127.5) - 1.0
    np.testing.assert_array_almost_equal(result_tf, expected_tf)
    assert result_tf.dtype == K.floatx()
    
    # Test 'torch' mode
    result_torch = _preprocess_numpy_input(x_int, 'channels_last', 'torch')
    
    # Should be converted to float and normalized to [0, 1] range
    expected_torch = x_int.astype(K.floatx()) / 255.0
    np.testing.assert_array_almost_equal(result_torch, expected_torch)
    assert result_torch.dtype == K.floatx()
    
    # Test 'caffe' mode
    result_caffe = _preprocess_numpy_input(x_int, 'channels_last', 'caffe')
    
    # Should be converted to float, normalized, and mean subtracted
    x_float = x_int.astype(K.floatx())
    expected_caffe = x_float[..., ::-1]  # BGR conversion
    expected_caffe[..., 0] -= 103.939
    expected_caffe[..., 1] -= 116.779
    expected_caffe[..., 2] -= 123.68
    np.testing.assert_array_almost_equal(result_caffe, expected_caffe)
    assert result_caffe.dtype == K.floatx()


def test_preprocess_numpy_input_already_float():
    """Test that function works correctly when input is already float."""
    x_float = np.array([[[0.5, 0.7, 0.9]]], dtype=np.float32)
    
    result = _preprocess_numpy_input(x_float, 'channels_last', 'tf')
    
    # Should still work correctly
    expected = (x_float / 127.5) - 1.0
    np.testing.assert_array_almost_equal(result, expected)
    assert result.dtype == K.floatx()


def test_preprocess_numpy_input_different_dtypes():
    """Test with various input dtypes."""
    test_cases = [
        np.uint8,
        np.uint16,
        np.int32,
        np.float64
    ]
    
    for dtype in test_cases:
        x = np.array([[[100, 150, 200]]], dtype=dtype)
        result = _preprocess_numpy_input(x, 'channels_last', 'tf')
        
        # All should be converted to K.floatx()
        assert result.dtype == K.floatx(), f"Failed for input dtype {dtype}"


def test_preprocess_numpy_input_preserves_shape():
    """Test that shape is preserved during preprocessing."""
    shapes = [
        (1, 224, 224, 3),
        (32, 64, 64, 3),
        (1, 3, 224, 224)  # channels_first
    ]
    
    for shape in shapes:
        x = np.random.randint(0, 255, shape, dtype=np.uint8)
        data_format = 'channels_first' if shape[1] == 3 else 'channels_last'
        
        result = _preprocess_numpy_input(x, data_format, 'tf')
        
        assert result.shape == shape, f"Shape changed from {shape} to {result.shape}"
        assert result.dtype == K.floatx()


if __name__ == '__main__':
    test_preprocess_numpy_input_dtype_conversion()
    test_preprocess_numpy_input_already_float()
    test_preprocess_numpy_input_different_dtypes()
    test_preprocess_numpy_input_preserves_shape()
    print("All tests passed!")