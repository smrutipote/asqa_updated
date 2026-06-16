import numpy as np
import pytest
from keras.models import Sequential
from keras.layers import Dense
from keras.wrappers.scikit_learn import KerasRegressor


def create_simple_model():
    model = Sequential()
    model.add(Dense(10, input_dim=5, activation='relu'))
    model.add(Dense(1, activation='linear'))
    model.compile(optimizer='adam', loss='mse')
    return model


def test_predict_squeeze_behavior_single_output():
    """Test that predict returns correct shape for single output regression"""
    regressor = KerasRegressor(build_fn=create_simple_model, epochs=1, verbose=0)
    
    # Create training data
    X_train = np.random.random((10, 5))
    y_train = np.random.random((10,))
    
    # Fit the model
    regressor.fit(X_train, y_train)
    
    # Test prediction with single sample
    X_test_single = np.random.random((1, 5))
    pred_single = regressor.predict(X_test_single)
    
    # With axis=-1, this should be shape () (scalar) instead of (1,)
    # The bug is that np.squeeze with axis=-1 removes the last dimension even when it shouldn't
    assert pred_single.shape == (1,), f"Expected shape (1,), got {pred_single.shape}"


def test_predict_squeeze_behavior_multiple_samples():
    """Test that predict returns correct shape for multiple samples"""
    regressor = KerasRegressor(build_fn=create_simple_model, epochs=1, verbose=0)
    
    # Create training data
    X_train = np.random.random((10, 5))
    y_train = np.random.random((10,))
    
    # Fit the model
    regressor.fit(X_train, y_train)
    
    # Test prediction with multiple samples
    X_test_multi = np.random.random((5, 5))
    pred_multi = regressor.predict(X_test_multi)
    
    # Should return shape (5,) for 5 samples
    assert pred_multi.shape == (5,), f"Expected shape (5,), got {pred_multi.shape}"


def create_multi_output_model():
    model = Sequential()
    model.add(Dense(10, input_dim=5, activation='relu'))
    model.add(Dense(3, activation='linear'))  # 3 outputs
    model.compile(optimizer='adam', loss='mse')
    return model


def test_predict_squeeze_multi_output_regression():
    """Test that predict preserves multiple outputs correctly"""
    regressor = KerasRegressor(build_fn=create_multi_output_model, epochs=1, verbose=0)
    
    # Create training data for multi-output
    X_train = np.random.random((10, 5))
    y_train = np.random.random((10, 3))
    
    # Fit the model
    regressor.fit(X_train, y_train)
    
    # Test prediction
    X_test = np.random.random((4, 5))
    pred = regressor.predict(X_test)
    
    # With axis=-1 squeeze, this will incorrectly remove the last dimension
    # Expected: (4, 3), but axis=-1 squeeze might make it (4,) if last dim is 1
    # or cause other shape issues
    assert pred.shape == (4, 3), f"Expected shape (4, 3), got {pred.shape}"


def test_predict_squeeze_edge_case_single_sample_multi_output():
    """Test edge case: single sample with multiple outputs"""
    regressor = KerasRegressor(build_fn=create_multi_output_model, epochs=1, verbose=0)
    
    # Create training data
    X_train = np.random.random((10, 5))
    y_train = np.random.random((10, 3))
    
    # Fit the model
    regressor.fit(X_train, y_train)
    
    # Test with single sample
    X_test_single = np.random.random((1, 5))
    pred_single = regressor.predict(X_test_single)
    
    # Should be (1, 3) but axis=-1 squeeze might cause issues
    assert pred_single.shape == (1, 3), f"Expected shape (1, 3), got {pred_single.shape}"