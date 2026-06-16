import numpy as np
import pytest
from keras import backend as K

@pytest.mark.skipif(K.backend() != 'tensorflow', reason='Test only for TensorFlow backend')
def test_update_operations_behavior():
    # Create initial variable
    x_init = np.ones((2, 3), dtype=np.float32)
    x_var = K.variable(x_init)

    # New value for update
    new_x = np.full((2, 3), 7.0, dtype=np.float32)

    # Test update
    update_op = K.update(x_var, new_x)
    K.eval(update_op)
    updated_val = K.eval(x_var)
    assert np.allclose(updated_val, new_x), f"Update failed: expected {new_x}, got {updated_val}"

    # Test update_add
    increment = np.full((2, 3), 3.0, dtype=np.float32)
    update_add_op = K.update_add(x_var, increment)
    K.eval(update_add_op)
    updated_add_val = K.eval(x_var)
    expected_add = new_x + increment
    assert np.allclose(updated_add_val, expected_add), f"Update_add failed: expected {expected_add}, got {updated_add_val}"

    # Test update_sub
    decrement = np.full((2, 3), 2.0, dtype=np.float32)
    update_sub_op = K.update_sub(x_var, decrement)
    K.eval(update_sub_op)
    updated_sub_val = K.eval(x_var)
    expected_sub = expected_add - decrement
    assert np.allclose(updated_sub_val, expected_sub), f"Update_sub failed: expected {expected_sub}, got {updated_sub_val}"

if __name__ == '__main__':
    pytest.main([__file__])
