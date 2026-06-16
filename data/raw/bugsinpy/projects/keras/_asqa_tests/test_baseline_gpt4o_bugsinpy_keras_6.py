import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.losses import mean_squared_error
from keras.engine import training_utils

def test_weighted_masked_objective_division_by_zero():
    # Define a simple loss function
    def simple_loss(y_true, y_pred):
        return mean_squared_error(y_true, y_pred)

    # Wrap it with weighted_masked_objective
    weighted_loss_fn = training_utils.weighted_masked_objective(simple_loss)

    # Create dummy data
    y_true = tf.constant([[1.0, 2.0], [3.0, 4.0]])
    y_pred = tf.constant([[1.0, 2.0], [3.0, 4.0]])

    # Case 1: mask is all ones (no masking)
    mask = tf.constant([[1.0, 1.0], [1.0, 1.0]])
    weights = None
    loss = weighted_loss_fn(y_true, y_pred, sample_weight=weights, mask=mask)
    print("Loss with full mask (no masking):", K.eval(loss))

    # Case 2: mask is all zeros (fully masked) - this triggers division by zero if no epsilon
    mask_zero = tf.constant([[0.0, 0.0], [0.0, 0.0]])
    try:
        loss_zero_mask = weighted_loss_fn(y_true, y_pred, sample_weight=weights, mask=mask_zero)
        loss_zero_mask_val = K.eval(loss_zero_mask)
        print("Loss with zero mask (fully masked):", loss_zero_mask_val)
    except Exception as e:
        print("Exception occurred with zero mask:", e)

    # Case 3: mask with some zeros and some ones
    mask_partial = tf.constant([[1.0, 0.0], [0.0, 1.0]])
    loss_partial_mask = weighted_loss_fn(y_true, y_pred, sample_weight=weights, mask=mask_partial)
    print("Loss with partial mask:", K.eval(loss_partial_mask))

if __name__ == '__main__':
    test_weighted_masked_objective_division_by_zero()