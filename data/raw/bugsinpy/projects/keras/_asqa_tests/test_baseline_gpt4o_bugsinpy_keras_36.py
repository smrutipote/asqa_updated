import numpy as np
import tensorflow as tf
from keras import backend as K

def test_separable_conv1d_strides_shape():
    # Create input tensor with shape (batch, length, channels)
    x = np.random.rand(1, 10, 3).astype(np.float32)
    depthwise_kernel = np.random.rand(3, 1, 1).astype(np.float32)  # depth_multiplier=1
    pointwise_kernel = np.random.rand(1, 1, 3).astype(np.float32)

    # Convert to tensors
    x_tf = tf.convert_to_tensor(x)
    depthwise_kernel_tf = tf.convert_to_tensor(depthwise_kernel)
    pointwise_kernel_tf = tf.convert_to_tensor(pointwise_kernel)

    # Use strides as an int
    strides = 2

    # Call separable_conv1d
    try:
        y = K.tf_backend.separable_conv1d(x_tf, depthwise_kernel_tf, pointwise_kernel_tf, strides=strides, padding='valid', data_format='channels_last')
        y_np = y.numpy()
        print('Output shape with int strides:', y_np.shape)
    except Exception as e:
        print('Error with int strides:', e)

    # Use strides as a tuple
    strides = (2,)
    try:
        y = K.tf_backend.separable_conv1d(x_tf, depthwise_kernel_tf, pointwise_kernel_tf, strides=strides, padding='valid', data_format='channels_last')
        y_np = y.numpy()
        print('Output shape with tuple strides:', y_np.shape)
    except Exception as e:
        print('Error with tuple strides:', e)

if __name__ == '__main__':
    test_separable_conv1d_strides_shape()
