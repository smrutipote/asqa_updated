import pytest
import numpy as np
import tensorflow as tf
from keras.layers import Conv2DTranspose
from keras.models import Sequential
from keras import backend as K


def test_conv2d_transpose_dilation_rate_parameter():
    """Test that Conv2DTranspose accepts dilation_rate parameter without error."""
    # This should not raise an error if dilation_rate is properly implemented
    layer = Conv2DTranspose(filters=32, kernel_size=3, dilation_rate=(2, 2))
    assert layer.dilation_rate == (2, 2)


def test_conv2d_transpose_dilation_rate_output_shape():
    """Test that Conv2DTranspose with dilation_rate produces correct output shape."""
    input_shape = (1, 28, 28, 1)
    x = np.random.random(input_shape)
    
    # Create layer with dilation_rate
    layer = Conv2DTranspose(filters=1, kernel_size=3, dilation_rate=(2, 2), padding='valid')
    
    # Build the layer
    layer.build(input_shape)
    
    # Compute output shape
    output_shape = layer.compute_output_shape(input_shape)
    
    # With dilation_rate=(2,2), kernel_size=3, the effective kernel size should be 5
    # For valid padding: output_size = (input_size - 1) * stride + effective_kernel_size
    # Expected: (28 - 1) * 1 + 5 = 32
    expected_shape = (1, 32, 32, 1)
    assert output_shape == expected_shape


def test_conv2d_transpose_dilation_rate_forward_pass():
    """Test that Conv2DTranspose with dilation_rate can perform forward pass."""
    if K.backend() != 'tensorflow':
        pytest.skip("This test requires TensorFlow backend")
    
    input_shape = (1, 10, 10, 1)
    x = tf.constant(np.random.random(input_shape), dtype=tf.float32)
    
    # Create layer with dilation_rate
    layer = Conv2DTranspose(filters=1, kernel_size=3, dilation_rate=(2, 2), padding='valid')
    
    # Build and call the layer
    layer.build(input_shape)
    output = layer(x)
    
    # Check that output has correct shape
    # With dilation_rate=(2,2), kernel_size=3, effective kernel size is 5
    # Output shape should be (1, 14, 14, 1)
    expected_output_shape = (1, 14, 14, 1)
    assert output.shape == expected_output_shape


def test_conv2d_transpose_dilation_rate_channels_first():
    """Test Conv2DTranspose with dilation_rate and channels_first data format."""
    if K.backend() != 'tensorflow':
        pytest.skip("This test requires TensorFlow backend")
    
    K.set_image_data_format('channels_first')
    
    try:
        input_shape = (1, 1, 10, 10)
        x = tf.constant(np.random.random(input_shape), dtype=tf.float32)
        
        # Create layer with dilation_rate and channels_first
        layer = Conv2DTranspose(filters=1, kernel_size=3, dilation_rate=(2, 2), 
                               padding='valid', data_format='channels_first')
        
        # Build and call the layer
        layer.build(input_shape)
        output = layer(x)
        
        # Check that output has correct shape for channels_first
        expected_output_shape = (1, 1, 14, 14)
        assert output.shape == expected_output_shape
        
    finally:
        K.set_image_data_format('channels_last')


def test_conv2d_transpose_dilation_rate_config():
    """Test that Conv2DTranspose dilation_rate is preserved in config."""
    layer = Conv2DTranspose(filters=32, kernel_size=3, dilation_rate=(3, 3))
    config = layer.get_config()
    
    # dilation_rate should be in config and not popped
    assert 'dilation_rate' in config
    assert config['dilation_rate'] == (3, 3)
    
    # Should be able to recreate layer from config
    new_layer = Conv2DTranspose.from_config(config)
    assert new_layer.dilation_rate == (3, 3)


def test_deconv_length_with_dilation():
    """Test that deconv_length function handles dilation parameter correctly."""
    from keras.utils.conv_utils import deconv_length
    
    # Test with dilation=1 (should be same as before)
    result1 = deconv_length(10, 1, 3, 'valid', None, dilation=1)
    result1_old = deconv_length(10, 1, 3, 'valid', None)  # Without dilation param
    assert result1 == result1_old
    
    # Test with dilation=2 (effective kernel size becomes 5)
    result2 = deconv_length(10, 1, 3, 'valid', None, dilation=2)
    # With kernel_size=3, dilation=2: effective_kernel = 3 + (3-1)*(2-1) = 5
    # deconv_length for valid: (10-1)*1 + 5 = 14
    assert result2 == 14


def test_conv2d_transpose_backend_dilation_rate():
    """Test that backend conv2d_transpose function accepts dilation_rate."""
    if K.backend() != 'tensorflow':
        pytest.skip("This test requires TensorFlow backend")
    
    # Test that backend function accepts dilation_rate parameter
    x = K.variable(np.random.random((1, 10, 10, 1)))
    kernel = K.variable(np.random.random((3, 3, 1, 1)))
    output_shape = (1, 12, 12, 1)
    
    # This should not raise an error
    result = K.conv2d_transpose(x, kernel, output_shape, 
                               strides=(1, 1), padding='valid',
                               dilation_rate=(1, 1))
    
    # Should be able to evaluate the result
    output = K.eval(result)
    assert output.shape == (1, 12, 12, 1)