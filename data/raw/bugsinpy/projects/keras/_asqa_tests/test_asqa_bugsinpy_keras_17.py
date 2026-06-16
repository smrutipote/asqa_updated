import numpy as np
import tensorflow as tf
from keras import backend as K
from keras.metrics import sparse_categorical_accuracy

def test_sparse_categorical_accuracy_shape_mismatch():
    """Test that exposes the bug where K.flatten breaks the accuracy calculation"""
    
    # Create test data where y_true has shape (3, 1) and y_pred has shape (3, 4)
    y_true = np.array([[0], [1], [2]], dtype=np.float32)  # Shape: (3, 1)
    y_pred = np.array([
        [0.9, 0.05, 0.03, 0.02],  # Correct prediction: class 0
        [0.1, 0.8, 0.05, 0.05],   # Correct prediction: class 1  
        [0.05, 0.05, 0.85, 0.05]  # Correct prediction: class 2
    ], dtype=np.float32)  # Shape: (3, 4)
    
    # Convert to tensors
    y_true_tensor = K.constant(y_true)
    y_pred_tensor = K.constant(y_pred)
    
    # Calculate accuracy using the modified function
    accuracy = sparse_categorical_accuracy(y_true_tensor, y_pred_tensor)
    accuracy_value = K.eval(accuracy)
    
    # The bug: K.flatten(y_true) creates shape (3,) but K.argmax(y_pred, axis=-1) also creates shape (3,)
    # However, the original y_true values [0, 1, 2] should match argmax results [0, 1, 2]
    # But K.flatten might not preserve the correct comparison
    
    # Expected: all predictions are correct, so accuracy should be [1.0, 1.0, 1.0]
    # With the bug, the shape mismatch or incorrect flattening will cause wrong results
    expected_accuracy = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    
    # This assertion should fail due to the bug in the modified code
    np.testing.assert_array_equal(accuracy_value, expected_accuracy)

def test_sparse_categorical_accuracy_original_vs_modified():
    """Test comparing original implementation vs modified to show the difference"""
    
    def original_sparse_categorical_accuracy(y_true, y_pred):
        return K.cast(K.equal(K.max(y_true, axis=-1),
                              K.cast(K.argmax(y_pred, axis=-1), K.floatx())),
                      K.floatx())
    
    # Test case with 2D y_true
    y_true = np.array([[1], [0], [2]], dtype=np.float32)
    y_pred = np.array([
        [0.1, 0.8, 0.1],  # Should predict class 1
        [0.9, 0.05, 0.05], # Should predict class 0  
        [0.1, 0.1, 0.8]    # Should predict class 2
    ], dtype=np.float32)
    
    y_true_tensor = K.constant(y_true)
    y_pred_tensor = K.constant(y_pred)
    
    # Original implementation
    original_result = original_sparse_categorical_accuracy(y_true_tensor, y_pred_tensor)
    original_value = K.eval(original_result)
    
    # Modified implementation  
    modified_result = sparse_categorical_accuracy(y_true_tensor, y_pred_tensor)
    modified_value = K.eval(modified_result)
    
    # The results should be the same, but the bug will make them different
    np.testing.assert_array_equal(original_value, modified_value)

def test_sparse_categorical_accuracy_wrong_flatten_behavior():
    """Test that shows K.flatten changes the semantic meaning incorrectly"""
    
    # Case where y_true contains the actual class indices
    y_true = np.array([[2], [0], [1]], dtype=np.float32)  # Classes: 2, 0, 1
    y_pred = np.array([
        [0.1, 0.1, 0.8],   # Predicts class 2 (correct)
        [0.9, 0.05, 0.05], # Predicts class 0 (correct)
        [0.05, 0.9, 0.05]  # Predicts class 1 (correct)
    ], dtype=np.float32)
    
    y_true_tensor = K.constant(y_true)
    y_pred_tensor = K.constant(y_pred)
    
    # Get the components to see what's happening
    flattened_y_true = K.eval(K.flatten(y_true_tensor))  # Should be [2, 0, 1]
    argmax_y_pred = K.eval(K.cast(K.argmax(y_pred_tensor, axis=-1), K.floatx()))  # Should be [2, 0, 1]
    
    # The accuracy calculation
    accuracy = sparse_categorical_accuracy(y_true_tensor, y_pred_tensor)
    accuracy_value = K.eval(accuracy)
    
    # All predictions are correct, so accuracy should be 1.0 for all samples
    expected = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    
    # This will fail because the modified code has a bug
    assert np.allclose(accuracy_value, expected), f"Expected {expected}, got {accuracy_value}"