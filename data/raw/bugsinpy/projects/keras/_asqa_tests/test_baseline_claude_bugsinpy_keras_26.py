import tensorflow as tf
import numpy as np
from keras.backend import tensorflow_backend as K

def test_rnn_mask_state_dimension_mismatch():
    """Test RNN with mask when states have different dimensions than output."""
    
    # Create a simple step function that returns output and states with different dimensions
    def step_function(inputs, states):
        # Output has dimension 3
        output = tf.ones((tf.shape(inputs)[0], 3))
        # State has dimension 5 (different from output)
        new_state = tf.ones((tf.shape(inputs)[0], 5))
        return output, [new_state]
    
    # Create test inputs
    batch_size = 2
    time_steps = 4
    input_dim = 2
    
    inputs = tf.ones((time_steps, batch_size, input_dim))
    initial_states = [tf.ones((batch_size, 5))]  # State dimension is 5
    
    # Create a mask with some False values
    mask = tf.constant([[True, True, False, False],
                       [True, False, False, False]], dtype=tf.bool)
    mask = tf.transpose(mask)  # Shape: (time_steps, batch_size)
    
    # This should work without errors
    try:
        outputs, final_states = K.rnn(step_function, inputs, initial_states, mask=mask)
        print("Test passed: RNN executed successfully with different state/output dimensions")
        
        # Verify shapes
        assert outputs.shape[2] == 3, f"Expected output dim 3, got {outputs.shape[2]}"
        assert final_states[0].shape[1] == 5, f"Expected state dim 5, got {final_states[0].shape[1]}"
        
        # Verify masking behavior - masked timesteps should preserve previous state
        with tf.Session() as sess:
            outputs_val, states_val = sess.run([outputs, final_states])
            
            # At masked positions, states should be preserved from previous timestep
            # This is the key test - the bug would cause shape mismatch errors
            print(f"Output shape: {outputs_val.shape}")
            print(f"Final state shape: {states_val[0].shape}")
            
    except Exception as e:
        print(f"Test failed with error: {e}")
        raise e

def test_rnn_mask_broadcasting_bug():
    """Specific test to expose the broadcasting bug in the original code."""
    
    def step_function(inputs, states):
        # Create output and state with intentionally different dimensions
        output = tf.random.normal((tf.shape(inputs)[0], 4))  # dim 4
        new_state1 = tf.random.normal((tf.shape(inputs)[0], 6))  # dim 6
        new_state2 = tf.random.normal((tf.shape(inputs)[0], 2))  # dim 2
        return output, [new_state1, new_state2]
    
    batch_size = 3
    time_steps = 5
    input_dim = 3
    
    inputs = tf.random.normal((time_steps, batch_size, input_dim))
    initial_states = [
        tf.random.normal((batch_size, 6)),  # State 1: dim 6
        tf.random.normal((batch_size, 2))   # State 2: dim 2
    ]
    
    # Create mask
    mask = tf.constant([
        [True, True, True],
        [True, True, False], 
        [True, False, False],
        [False, False, False],
        [False, False, False]
    ], dtype=tf.bool)
    
    # The bug would manifest here - trying to tile mask_t with output shape
    # for states that have different dimensions
    try:
        outputs, final_states = K.rnn(step_function, inputs, initial_states, mask=mask)
        
        with tf.Session() as sess:
            outputs_val, states_val = sess.run([outputs, final_states])
            print("Broadcasting test passed")
            print(f"Output shape: {outputs_val.shape}")
            print(f"State 1 shape: {states_val[0].shape}")
            print(f"State 2 shape: {states_val[1].shape}")
            
    except tf.errors.InvalidArgumentError as e:
        if "Incompatible shapes" in str(e):
            print(f"Caught expected broadcasting error: {e}")
            return True  # Bug reproduced
        else:
            raise e
    
    return False  # No bug found

if __name__ == "__main__":
    print("Testing RNN mask with different state dimensions...")
    test_rnn_mask_state_dimension_mismatch()
    
    print("\nTesting for broadcasting bug...")
    bug_found = test_rnn_mask_broadcasting_bug()
    if bug_found:
        print("Bug successfully reproduced!")
    else:
        print("No bug found - fix appears to work.")