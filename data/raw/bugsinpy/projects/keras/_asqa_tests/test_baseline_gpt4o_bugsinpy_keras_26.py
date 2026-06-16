import tensorflow as tf
import numpy as np
from keras import backend as K

def step_function(input_t, states):
    # Simple RNN step: output = input + state
    output = input_t + states[0]
    new_state = output
    return output, [new_state]

def test_rnn_masking_behavior():
    # Create inputs: batch_size=2, timesteps=3, features=4
    inputs = tf.constant([[[1., 2., 3., 4.],
                           [5., 6., 7., 8.],
                           [9., 10., 11., 12.]],
                          [[13., 14., 15., 16.],
                           [17., 18., 19., 20.],
                           [21., 22., 23., 24.]]], dtype=tf.float32)

    # Initial states: one state with shape (batch_size, features)
    initial_states = [tf.zeros((2, 4), dtype=tf.float32)]

    # Mask: shape (batch_size, timesteps), boolean
    # Mask out the last timestep of the first batch, and second timestep of second batch
    mask = tf.constant([[True, True, False],
                        [True, False, True]], dtype=tf.bool)

    # Run K.rnn with the mask
    # We use the tensorflow backend rnn function directly
    # The rnn function signature: rnn(step_function, inputs, initial_states, mask=mask)

    # We need to import the tensorflow_backend rnn function
    from keras.backend.tensorflow_backend import rnn

    outputs, states = rnn(step_function, inputs, initial_states, mask=mask)

    # Evaluate outputs and states
    with tf.Session() as sess:
        outputs_val, states_val = sess.run([outputs, states])

        # Check that outputs and states respect the mask
        # For masked timesteps, outputs and states should be equal to previous states

        # For batch 0, timestep 2 is masked, so output and state at timestep 2 should equal state at timestep 1
        # For batch 1, timestep 1 is masked, so output and state at timestep 1 should equal state at timestep 0

        # Extract outputs for batch 0
        batch0_outputs = outputs_val[:, 0, :]
        batch1_outputs = outputs_val[:, 1, :]

        # Check batch 0 timestep 2
        assert np.allclose(batch0_outputs[2], batch0_outputs[1]), 
            "Batch 0 timestep 2 output does not match timestep 1 output as expected due to masking"

        # Check batch 1 timestep 1
        assert np.allclose(batch1_outputs[1], batch1_outputs[0]), 
            "Batch 1 timestep 1 output does not match timestep 0 output as expected due to masking"

        print("Test passed: Masking behavior in rnn outputs and states is correct.")

if __name__ == '__main__':
    test_rnn_masking_behavior()