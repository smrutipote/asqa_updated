import pytest
import numpy as np
import tensorflow as tf
from keras.backend import tensorflow_backend as K


def test_separable_conv1d_strides_nhwc_format():
    """Test that separable_conv1d handles strides correctly in NHWC format"""
    # Set up test data
    batch_size = 2
    input_length = 10
    input_channels = 3
    output_channels = 6
    kernel_size = 3
    strides = 2
    
    # Create input tensor in NHWC format (batch, length, channels)
    x = tf.constant(np.random.random((batch_size, input_length, input_channels)), dtype=tf.float32)
    
    # Create kernels
    depthwise_kernel = tf.constant(np.random.random((kernel_size, input_channels, 1)), dtype=tf.float32)
    pointwise_kernel = tf.constant(np.random.random((1, input_channels, output_channels)), dtype=tf.float32)
    
    # Set data format to channels_last (NHWC)
    original_format = K.image_data_format()
    K.set_image_data_format('channels_last')
    
    try:
        # This should work without error
        result = K.separable_conv1d(x, depthwise_kernel, pointwise_kernel, strides=strides)
        
        # Expected output length calculation: (input_length - kernel_size) // strides + 1
        expected_length = (input_length - kernel_size) // strides + 1
        
        # The result should have shape (batch_size, expected_length, output_channels)
        expected_shape = (batch_size, expected_length, output_channels)
        
        # This assertion will fail with the buggy code because strides * 2 creates incorrect stride values
        assert result.shape == expected_shape, f"Expected shape {expected_shape}, got {result.shape}"
        
    finally:
        K.set_image_data_format(original_format)


def test_separable_conv1d_strides_nchw_format():
    """Test that separable_conv1d handles strides correctly in NCHW format"""
    # Set up test data
    batch_size = 2
    input_length = 10
    input_channels = 3
    output_channels = 6
    kernel_size = 3
    strides = 2
    
    # Create input tensor in NCHW format (batch, channels, length)
    x = tf.constant(np.random.random((batch_size, input_channels, input_length)), dtype=tf.float32)
    
    # Create kernels
    depthwise_kernel = tf.constant(np.random.random((kernel_size, input_channels, 1)), dtype=tf.float32)
    pointwise_kernel = tf.constant(np.random.random((1, input_channels, output_channels)), dtype=tf.float32)
    
    # Set data format to channels_first (NCHW)
    original_format = K.image_data_format()
    K.set_image_data_format('channels_first')
    
    try:
        # This should work without error
        result = K.separable_conv1d(x, depthwise_kernel, pointwise_kernel, strides=strides)
        
        # Expected output length calculation: (input_length - kernel_size) // strides + 1
        expected_length = (input_length - kernel_size) // strides + 1
        
        # The result should have shape (batch_size, output_channels, expected_length)
        expected_shape = (batch_size, output_channels, expected_length)
        
        # This assertion will fail with the buggy code because strides * 2 creates incorrect stride values
        assert result.shape == expected_shape, f"Expected shape {expected_shape}, got {result.shape}"
        
    finally:
        K.set_image_data_format(original_format)


def test_separable_conv1d_strides_tuple_input():
    """Test separable_conv1d with strides as tuple instead of integer"""
    batch_size = 2
    input_length = 8
    input_channels = 2
    output_channels = 4
    kernel_size = 3
    strides = (3,)  # Tuple format
    
    x = tf.constant(np.random.random((batch_size, input_length, input_channels)), dtype=tf.float32)
    depthwise_kernel = tf.constant(np.random.random((kernel_size, input_channels, 1)), dtype=tf.float32)
    pointwise_kernel = tf.constant(np.random.random((1, input_channels, output_channels)), dtype=tf.float32)
    
    original_format = K.image_data_format()
    K.set_image_data_format('channels_last')
    
    try:
        result = K.separable_conv1d(x, depthwise_kernel, pointwise_kernel, strides=strides)
        
        expected_length = (input_length - kernel_size) // strides[0] + 1
        expected_shape = (batch_size, expected_length, output_channels)
        
        # The bug will cause this to fail because strides * 2 on a tuple creates (3, 3) instead of (3,)
        assert result.shape == expected_shape, f"Expected shape {expected_shape}, got {result.shape}"
        
    finally:
        K.set_image_data_format(original_format)