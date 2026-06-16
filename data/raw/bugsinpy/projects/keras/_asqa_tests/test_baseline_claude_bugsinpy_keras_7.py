import numpy as np
import pytest
from keras.models import Sequential
from keras.layers import Dense
from keras.wrappers.scikit_learn import KerasRegressor
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split


def create_model():
    """Create a simple regression model for testing."""
    model = Sequential()
    model.add(Dense(10, input_dim=5, activation='relu'))
    model.add(Dense(1, activation='linear'))
    model.compile(optimizer='adam', loss='mse')
    return model


def test_keras_regressor_predict_shape_single_output():
    """Test that predict returns correct shape for single output regression."""
    # Create synthetic data
    X, y = make_regression(n_samples=100, n_features=5, n_targets=1, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create KerasRegressor
    regressor = KerasRegressor(build_fn=create_model, epochs=1, verbose=0)
    
    # Fit the model
    regressor.fit(X_train, y_train)
    
    # Make predictions
    predictions = regressor.predict(X_test)
    
    # Test shape - should be 1D array for single output
    assert predictions.ndim == 1, f"Expected 1D array, got {predictions.ndim}D array"
    assert predictions.shape == (X_test.shape[0],), f"Expected shape {(X_test.shape[0],)}, got {predictions.shape}"
    
    # Test that predictions are not squeezed too much (no scalar for single sample)
    single_prediction = regressor.predict(X_test[:1])
    assert single_prediction.ndim == 1, f"Single prediction should be 1D, got {single_prediction.ndim}D"
    assert single_prediction.shape == (1,), f"Single prediction shape should be (1,), got {single_prediction.shape}"


def test_keras_regressor_predict_shape_multi_output():
    """Test that predict preserves correct shape for multi-output regression."""
    def create_multi_output_model():
        model = Sequential()
        model.add(Dense(10, input_dim=5, activation='relu'))
        model.add(Dense(3, activation='linear'))  # 3 outputs
        model.compile(optimizer='adam', loss='mse')
        return model
    
    # Create synthetic multi-output data
    X, y = make_regression(n_samples=100, n_features=5, n_targets=3, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create KerasRegressor
    regressor = KerasRegressor(build_fn=create_multi_output_model, epochs=1, verbose=0)
    
    # Fit the model
    regressor.fit(X_train, y_train)
    
    # Make predictions
    predictions = regressor.predict(X_test)
    
    # Test shape - should preserve multi-output structure
    expected_shape = (X_test.shape[0], 3)
    assert predictions.shape == expected_shape, f"Expected shape {expected_shape}, got {predictions.shape}"
    assert predictions.ndim == 2, f"Expected 2D array for multi-output, got {predictions.ndim}D array"


def test_keras_regressor_predict_edge_cases():
    """Test edge cases for predict method."""
    regressor = KerasRegressor(build_fn=create_model, epochs=1, verbose=0)
    
    # Create minimal data
    X_train = np.random.random((10, 5))
    y_train = np.random.random(10)
    
    regressor.fit(X_train, y_train)
    
    # Test with single sample
    single_sample = X_train[:1]
    pred = regressor.predict(single_sample)
    assert pred.shape == (1,), f"Single sample prediction shape should be (1,), got {pred.shape}"
    
    # Test with empty array (edge case)
    empty_X = np.empty((0, 5))
    empty_pred = regressor.predict(empty_X)
    assert empty_pred.shape == (0,), f"Empty prediction shape should be (0,), got {empty_pred.shape}"


if __name__ == '__main__':
    test_keras_regressor_predict_shape_single_output()
    test_keras_regressor_predict_shape_multi_output()
    test_keras_regressor_predict_edge_cases()
    print("All tests passed!")