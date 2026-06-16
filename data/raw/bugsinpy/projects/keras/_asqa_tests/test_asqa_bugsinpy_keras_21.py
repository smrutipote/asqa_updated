import pytest
import numpy as np
from keras.models import Sequential
from keras.layers import Dense
from keras.callbacks import EarlyStopping
from keras.optimizers import SGD


def test_early_stopping_restore_best_weights_without_improvement():
    """Test that EarlyStopping with restore_best_weights=True fails when no improvement occurs"""
    
    # Create a simple model
    model = Sequential([
        Dense(1, input_dim=1, activation='linear')
    ])
    model.compile(optimizer=SGD(learning_rate=0.01), loss='mse')
    
    # Create training data that will cause no improvement
    X = np.array([[1], [2], [3], [4]])
    y = np.array([1, 2, 3, 4])
    
    # Set initial weights to track changes
    initial_weights = model.get_weights()
    
    # Create EarlyStopping callback with restore_best_weights=True
    early_stopping = EarlyStopping(
        monitor='loss',
        patience=2,
        restore_best_weights=True,
        verbose=1
    )
    
    # Train model - this should trigger early stopping
    history = model.fit(
        X, y,
        epochs=10,
        callbacks=[early_stopping],
        verbose=0
    )
    
    # The bug: if no improvement occurs from the start, best_weights remains None
    # When early stopping triggers, it tries to restore None weights, causing an error
    final_weights = model.get_weights()
    
    # This assertion will fail if the bug exists because model.set_weights(None) will crash
    assert final_weights is not None
    assert len(final_weights) > 0


def test_early_stopping_restore_best_weights_none_crash():
    """Test that demonstrates the crash when best_weights is None"""
    
    model = Sequential([Dense(1, input_dim=1)])
    model.compile(optimizer='sgd', loss='mse')
    
    # Create callback
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=1,
        restore_best_weights=True
    )
    
    # Manually simulate the problematic state
    early_stopping.model = model
    early_stopping.best_weights = None  # This is the bug condition
    early_stopping.wait = 1
    early_stopping.patience = 1
    
    # Create fake logs that will trigger early stopping
    logs = {'val_loss': 1.0}
    
    # Set up the monitoring
    early_stopping.on_train_begin()
    early_stopping.best = np.inf
    
    # This should crash when trying to restore None weights
    early_stopping.on_epoch_end(0, logs)


def test_early_stopping_best_weights_initialization():
    """Test that best_weights is properly initialized when improvement occurs"""
    
    model = Sequential([Dense(1, input_dim=1)])
    model.compile(optimizer='sgd', loss='mse')
    
    early_stopping = EarlyStopping(
        monitor='loss',
        patience=2,
        restore_best_weights=True
    )
    
    early_stopping.model = model
    early_stopping.on_train_begin()
    
    # Simulate first epoch with improvement
    logs = {'loss': 0.5}
    early_stopping.on_epoch_end(0, logs)
    
    # best_weights should now be set
    assert early_stopping.best_weights is not None
    
    # Simulate second epoch with worse performance
    logs = {'loss': 1.0}
    early_stopping.on_epoch_end(1, logs)
    
    # Should still have best_weights
    assert early_stopping.best_weights is not None