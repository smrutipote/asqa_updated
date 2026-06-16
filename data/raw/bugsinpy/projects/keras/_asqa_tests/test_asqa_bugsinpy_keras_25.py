import numpy as np
import pytest
from keras.applications.imagenet_utils import _preprocess_numpy_input
from keras import backend as K


def test_preprocess_numpy_input_dtype_conversion_overflow():
    """Test that dtype conversion doesn't cause overflow for large integer values"""
    # Create input with large integer values that could overflow when converted to float32
    x = np.array([[[255, 128, 64]]], dtype=np.uint8)
    
    # Test with tf mode
    result = _preprocess_numpy_input(x, data_format='channels_last', mode='tf')
    
    # The bug: conversion to floatx() happens before scaling, potentially causing issues
    # For tf mode: (x / 127.5) - 1, so 255 should become (255/127.5) - 1 = 1.0
    expected = np.array([[[1.0, 0.003921569, -0.49803922]]], dtype=K.floatx())
    
    np.testing.assert_allclose(result, expected, rtol=1e-6)


def test_preprocess_numpy_input_preserves_precision():
    """Test that precision is maintained during preprocessing"""
    # Use float64 input to test if precision is lost due to early conversion
    x = np.array([[[0.123456789]]], dtype=np.float64)
    
    result = _preprocess_numpy_input(x, data_format='channels_last', mode='tf')
    
    # The result should maintain reasonable precision
    # tf mode: (0.123456789 / 127.5) - 1 = -0.999031373
    expected_value = (0.123456789 / 127.5) - 1
    
    # This test will fail if the early conversion to floatx() reduces precision
    assert abs(result[0, 0, 0] - expected_value) < 1e-7


def test_preprocess_numpy_input_integer_boundary_values():
    """Test preprocessing with boundary integer values"""
    # Test with maximum uint8 value
    x = np.array([[[255]]], dtype=np.uint8)
    
    result = _preprocess_numpy_input(x, data_format='channels_last', mode='tf')
    
    # For tf mode with value 255: (255 / 127.5) - 1 = 1.0
    assert result[0, 0, 0] == 1.0
    
    # Test with minimum value
    x = np.array([[[0]]], dtype=np.uint8)
    result = _preprocess_numpy_input(x, data_format='channels_last', mode='tf')
    
    # For tf mode with value 0: (0 / 127.5) - 1 = -1.0
    assert result[0, 0, 0] == -1.0


def test_preprocess_numpy_input_caffe_mode_dtype_handling():
    """Test that caffe mode handles dtype conversion correctly"""
    # Test with RGB values that should be converted to BGR
    x = np.array([[[255, 128, 64]]], dtype=np.uint8)
    
    result = _preprocess_numpy_input(x, data_format='channels_last', mode='caffe')
    
    # Caffe mode subtracts ImageNet mean: [103.939, 116.779, 123.68]
    # After dtype conversion and BGR conversion: [64, 128, 255] - [123.68, 116.779, 103.939]
    expected_b = 64.0 - 123.68  # -59.68
    expected_g = 128.0 - 116.779  # 11.221
    expected_r = 255.0 - 103.939  # 151.061
    
    np.testing.assert_allclose(result[0, 0, :], [expected_b, expected_g, expected_r], rtol=1e-4)


def test_preprocess_numpy_input_torch_mode_dtype_consistency():
    """Test torch mode with different input dtypes"""
    # Test with int32 input
    x = np.array([[[255, 128, 64]]], dtype=np.int32)
    
    result = _preprocess_numpy_input(x, data_format='channels_last', mode='torch')
    
    # Torch mode: (x/255.0 - mean) / std where mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    expected_r = (255.0/255.0 - 0.485) / 0.229  # 2.2489
    expected_g = (128.0/255.0 - 0.456) / 0.224  # 0.2098
    expected_b = (64.0/255.0 - 0.406) / 0.225   # -0.6844
    
    np.testing.assert_allclose(result[0, 0, :], [expected_r, expected_g, expected_b], rtol=1e-3)