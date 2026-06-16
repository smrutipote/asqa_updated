import numpy as np
from keras.models import Sequential
from keras.layers import Dense
from keras.wrappers.scikit_learn import KerasRegressor
from sklearn.utils.validation import check_random_state

def build_model():
    model = Sequential()
    model.add(Dense(1, input_dim=1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

def test_keras_regressor_predict_squeeze_shape():
    # Create sample data
    rng = check_random_state(42)
    X = rng.rand(10, 1)
    y = 3 * X[:, 0] + 2

    # Initialize KerasRegressor
    reg = KerasRegressor(build_fn=build_model, epochs=1, batch_size=1, verbose=0)
    reg.fit(X, y)

    # Predict
    preds = reg.predict(X)

    # The output shape should be (10,), not (10, 1) or (10, 1, 1)
    assert preds.shape == (10,), f"Expected shape (10,), got {preds.shape}"

    # Check that the output is a 1D array
    assert preds.ndim == 1, f"Expected 1D array, got {preds.ndim}D"

if __name__ == '__main__':
    test_keras_regressor_predict_squeeze_shape()
    print("Test passed.")
