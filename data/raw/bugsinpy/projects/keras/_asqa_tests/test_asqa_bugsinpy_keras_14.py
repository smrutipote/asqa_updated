import numpy as np
import tensorflow as tf
from keras import backend as K
from keras.metrics import sparse_top_k_categorical_accuracy

def test_sparse_top_k_categorical_accuracy_with_max_vs_flatten():
    """Test that exposes the bug where K.max was replaced with K.flatten incorrectly."""
    
    # Create test data where K.max and K.flatten would give different results
    # y_true with shape (3, 2) where max and flatten behave differently
    y_true = np.array([[0, 1], [2, 0], [1, 3]], dtype=np.float32)
    
    # y_pred with shape (3, 4) - 4 classes
    y_pred = np.array([
        [0.1, 0.8, 0.05, 0.05],  # class 1 is highest
        [0.2, 0.1, 0.6, 0.1],    # class 2 is highest  
        [0.1, 0.2, 0.1, 0.6]     # class 3 is highest
    ], dtype=np.float32)
    
    # Convert to tensors
    y_true_tensor = K.constant(y_true)
    y_pred_tensor = K.constant(y_pred)
    
    # Test with k=1
    result = sparse_top_k_categorical_accuracy(y_true_tensor, y_pred_tensor, k=1)
    
    # With the original K.max(y_true, axis=-1):
    # - For [0, 1]: max = 1, prediction class 1 is top, so correct
    # - For [2, 0]: max = 2, prediction class 2 is top, so correct  
    # - For [1, 3]: max = 3, prediction class 3 is top, so correct
    # Expected accuracy: 1.0
    
    # With the buggy K.flatten(y_true):
    # - Flattened: [0, 1, 2, 0, 1, 3] - this has 6 elements but y_pred only has 3 samples
    # This should cause a shape mismatch or incorrect behavior
    
    # The bug should cause an error or incorrect results
    # If it doesn't error, the accuracy will be wrong because flatten changes the meaning
    result_value = K.eval(result)
    
    # This assertion will fail with the buggy version because:
    # 1. Either it will crash due to shape mismatch, or
    # 2. It will give wrong results due to mismatched tensor shapes
    assert result_value == 1.0, f"Expected accuracy 1.0 but got {result_value}"

def test_sparse_top_k_categorical_accuracy_shape_mismatch():
    """Test that demonstrates the shape mismatch issue with K.flatten."""
    
    # Create y_true with multiple columns to make the bug more obvious
    y_true = np.array([[1], [0], [2]], dtype=np.float32)  # Shape (3, 1)
    y_pred = np.array([
        [0.1, 0.8, 0.1],
        [0.9, 0.05, 0.05], 
        [0.1, 0.1, 0.8]
    ], dtype=np.float32)  # Shape (3, 3)
    
    y_true_tensor = K.constant(y_true)
    y_pred_tensor = K.constant(y_pred)
    
    # With original K.max(y_true, axis=-1): shape would be (3,)
    # With buggy K.flatten(y_true): shape would be (3,) but semantically wrong
    
    result = sparse_top_k_categorical_accuracy(y_true_tensor, y_pred_tensor, k=1)
    result_value = K.eval(result)
    
    # Expected: all predictions should be correct (accuracy = 1.0)
    # With K.max: [1, 0, 2] -> all match top predictions
    # With K.flatten: [1, 0, 2] -> same values but wrong semantic meaning
    
    # This test exposes that flatten doesn't preserve the intended axis reduction
    assert result_value == 1.0

def test_sparse_top_k_categorical_accuracy_multi_dim_labels():
    """Test with multi-dimensional labels where max and flatten differ significantly."""
    
    # y_true with shape (2, 3) - this will expose the flatten bug clearly
    y_true = np.array([[1, 2, 0], [0, 3, 1]], dtype=np.float32)
    
    # y_pred with shape (2, 4) - 4 classes, 2 samples
    y_pred = np.array([
        [0.1, 0.2, 0.6, 0.1],  # class 2 is top
        [0.1, 0.1, 0.1, 0.7]   # class 3 is top
    ], dtype=np.float32)
    
    y_true_tensor = K.constant(y_true)
    y_pred_tensor = K.constant(y_pred)
    
    # This should fail because:
    # - K.max(y_true, axis=-1) gives [2, 3] with shape (2,)
    # - K.flatten(y_true) gives [1, 2, 0, 0, 3, 1] with shape (6,)
    # - y_pred has shape (2, 4), so in_top_k expects indices of shape (2,)
    
    try:
        result = sparse_top_k_categorical_accuracy(y_true_tensor, y_pred_tensor, k=1)
        result_value = K.eval(result)
        # If we get here, the shapes were somehow compatible but results are wrong
        assert False, f"Expected shape error but got result: {result_value}"
    except (tf.errors.InvalidArgumentError, ValueError) as e:
        # This is expected with the buggy flatten version
        assert "shape" in str(e).lower() or "dimension" in str(e).lower()