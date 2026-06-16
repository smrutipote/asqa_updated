import numpy as np
import tensorflow as tf
from keras import backend as K
from keras.layers import Conv2DTranspose

def test_conv2d_transpose_with_dilation():
    # Create a simple input tensor
    input_shape = (1, 4, 4, 1)  # NHWC format
    x_np = np.arange(np.prod(input_shape)).reshape(input_shape).astype(np.float32)
    x = tf.constant(x_np)

    # Create a kernel for Conv2DTranspose
    kernel_shape = (3, 3, 1, 1)  # (height, width, output_channels, input_channels)
    kernel_np = np.ones(kernel_shape, dtype=np.float32)
    kernel = tf.constant(kernel_np)

    # Output shape calculation for dilation_rate=(2, 2)
    # Using Keras conv_utils.deconv_length to compute expected output size
    from keras.utils import conv_utils
    stride = (1, 1)
    dilation_rate = (2, 2)
    input_height, input_width = input_shape[1], input_shape[2]
    kernel_h, kernel_w = kernel_shape[0], kernel_shape[1]

    out_height = conv_utils.deconv_length(input_height, stride[0], kernel_h, 'valid', None, dilation_rate[0])
    out_width = conv_utils.deconv_length(input_width, stride[1], kernel_w, 'valid', None, dilation_rate[1])
    output_shape = (input_shape[0], out_height, out_width, 1)

    # Use the backend conv2d_transpose function with dilation_rate
    y = K.conv2d_transpose(x, kernel, output_shape=output_shape, strides=stride, padding='valid', data_format='channels_last', dilation_rate=dilation_rate)

    # Evaluate the output
    y_np = K.eval(y)

    # Check output shape
    assert y_np.shape == output_shape, f"Expected output shape {output_shape}, got {y_np.shape}"

    print("conv2d_transpose with dilation_rate test passed. Output shape:", y_np.shape)


if __name__ == '__main__':
    test_conv2d_transpose_with_dilation()
