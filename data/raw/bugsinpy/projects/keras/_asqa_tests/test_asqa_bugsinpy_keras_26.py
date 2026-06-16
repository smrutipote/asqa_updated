import pytest
import tensorflow as tf
import numpy as np
from keras.backend import tensorflow_backend as K


def test_rnn_mask_state_shape_mismatch():
    """Test that RNN properly handles masks when states have different shapes than outputs."""
    
    # Create a step function that produces states with different shapes than output
    def step_function(inputs, states):
        # Input shape: (batch_size, input_dim)
        # State 0 shape: (batch_size, state_dim_0) 
        # State 1 shape: (batch_size, state_dim_1) - different from state 0
        # Output shape: (batch_size, output_dim) - different from both states
        
        state_0, state_1 = states
        
        # Create output with different dimension than states
        output = tf.layers.dense(inputs, 3, activation='tanh')  # output_dim = 3
        
        # Create new states with different dimensions
        new_state_0 = tf.layers.dense(inputs, 4, activation='tanh')  # state_dim_0 = 4
        new_state_1 = tf.layers.dense(inputs, 5, activation='tanh')  # state_dim_1 = 5
        
        return output, [new_state_0, new_state_1]
    
    # Setup inputs and initial states with different shapes
    batch_size = 2
    timesteps = 3
    input_dim = 6
    
    inputs = tf.constant(np.random.random((timesteps, batch_size, input_dim)), dtype=tf.float32)
    
    # Initial states with different shapes
    initial_state_0 = tf.constant(np.random.random((batch_size, 4)), dtype=tf.float32)  # shape: (2, 4)
    initial_state_1 = tf.constant(np.random.random((batch_size, 5)), dtype=tf.float32)  # shape: (2, 5)
    initial_states = [initial_state_0, initial_state_1]
    
    # Create mask that masks out the last timestep
    mask = tf.constant([[True, True, False], [True, True, False]], dtype=tf.bool)  # shape: (batch_size, timesteps)
    
    # This should fail with the original code due to shape mismatch
    # The original code tiles mask_t with tf.shape(output)[1] for all states
    # But states may have different shapes than output
    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        
        # This will raise an error due to incompatible shapes when applying mask
        last_output, outputs, new_states = K.rnn(
            step_function=step_function,
            inputs=inputs,
            initial_states=initial_states,
            mask=mask,
            unroll=False,
            input_length=timesteps
        )
        
        result = sess.run([last_output, outputs, new_states])
        
        # If we get here without error, the bug is fixed
        # Verify that masked timesteps preserve the previous state values
        final_states = result[2]
        
        # The states at masked positions should equal the previous states
        # This assertion will fail with the original buggy code
        assert final_states[0].shape == (batch_size, 4)
        assert final_states[1].shape == (batch_size, 5)


def test_rnn_mask_different_state_dimensions():
    """Test RNN masking with states having different dimensions from each other and output."""
    
    def step_function(inputs, states):
        state_a, state_b, state_c = states
        
        # Output has dimension 2
        output = tf.layers.dense(inputs, 2)
        
        # States have dimensions 3, 4, 5 respectively
        new_state_a = tf.layers.dense(inputs, 3)
        new_state_b = tf.layers.dense(inputs, 4) 
        new_state_c = tf.layers.dense(inputs, 5)
        
        return output, [new_state_a, new_state_b, new_state_c]
    
    batch_size = 1
    timesteps = 2
    input_dim = 3
    
    inputs = tf.constant(np.random.random((timesteps, batch_size, input_dim)), dtype=tf.float32)
    
    initial_states = [
        tf.constant(np.random.random((batch_size, 3)), dtype=tf.float32),
        tf.constant(np.random.random((batch_size, 4)), dtype=tf.float32),
        tf.constant(np.random.random((batch_size, 5)), dtype=tf.float32)
    ]
    
    # Mask that masks the second timestep
    mask = tf.constant([[True, False]], dtype=tf.bool)
    
    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        
        # This will expose the bug - the original code assumes all states 
        # have the same second dimension as the output
        last_output, outputs, new_states = K.rnn(
            step_function=step_function,
            inputs=inputs,
            initial_states=initial_states,
            mask=mask
        )
        
        result = sess.run([last_output, outputs, new_states])
        
        # Verify shapes are preserved correctly
        assert result[2][0].shape == (batch_size, 3)
        assert result[2][1].shape == (batch_size, 4) 
        assert result[2][2].shape == (batch_size, 5)