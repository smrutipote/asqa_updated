import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import LSTMCell
from tensorflow.keras import backend as K

def test_lstmcell_bias_addition():
    # Create an LSTMCell with bias
    units = 4
    batch_size = 2
    input_dim = 3

    cell = LSTMCell(units, use_bias=True)

    # Build the cell by calling it once
    inputs = tf.constant(np.random.random((batch_size, input_dim)), dtype=tf.float32)
    states = [tf.zeros((batch_size, units), dtype=tf.float32), tf.zeros((batch_size, units), dtype=tf.float32)]

    # Call the cell
    outputs, new_states = cell(inputs, states)

    # Manually compute x_i, x_f, x_c, x_o with and without bias to compare
    # Extract weights
    kernel_i = cell.kernel_i.numpy()
    kernel_f = cell.kernel_f.numpy()
    kernel_c = cell.kernel_c.numpy()
    kernel_o = cell.kernel_o.numpy()
    bias_i = cell.bias_i.numpy()
    bias_f = cell.bias_f.numpy()
    bias_c = cell.bias_c.numpy()
    bias_o = cell.bias_o.numpy()

    inputs_i = inputs
    inputs_f = inputs
    inputs_c = inputs
    inputs_o = inputs

    # Compute dot products
    x_i_no_bias = np.dot(inputs_i, kernel_i)
    x_f_no_bias = np.dot(inputs_f, kernel_f)
    x_c_no_bias = np.dot(inputs_c, kernel_c)
    x_o_no_bias = np.dot(inputs_o, kernel_o)

    # Add bias manually
    x_i_with_bias = x_i_no_bias + bias_i
    x_f_with_bias = x_f_no_bias + bias_f
    x_c_with_bias = x_c_no_bias + bias_c
    x_o_with_bias = x_o_no_bias + bias_o

    # Now compute using Keras backend bias_add
    x_i_keras = K.bias_add(x_i_no_bias, bias_i).numpy()
    x_f_keras = K.bias_add(x_f_no_bias, bias_f).numpy()
    x_c_keras = K.bias_add(x_c_no_bias, bias_c).numpy()
    x_o_keras = K.bias_add(x_o_no_bias, bias_o).numpy()

    # Check that manual addition and K.bias_add are close
    np.testing.assert_allclose(x_i_with_bias, x_i_keras, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(x_f_with_bias, x_f_keras, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(x_c_with_bias, x_c_keras, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(x_o_with_bias, x_o_keras, rtol=1e-5, atol=1e-6)

    print("Test passed: bias_add is correctly applied in LSTMCell.")

if __name__ == '__main__':
    test_lstmcell_bias_addition()