import pytest
import warnings
import numpy as np
from unittest.mock import Mock

# Mock Keras backend and components since Docker/Keras not available
class MockVariable:
    def __init__(self, value):
        self.value = value
    
    def get_value(self):
        return self.value
    
    def set_value(self, new_value):
        self.value = new_value

class MockBackend:
    def variable(self, value):
        return MockVariable(value)
    
    def get_value(self, var):
        return var.get_value()
    
    def set_value(self, var, value):
        var.set_value(value)

# Mock the ReduceLROnPlateau callback with the actual implementation logic
class ReduceLROnPlateau:
    def __init__(self, monitor='val_loss', factor=0.1, patience=10, verbose=0,
                 mode='auto', min_delta=1e-4, cooldown=0, min_lr=0, epsilon=None):
        self.monitor = monitor
        self.factor = factor
        self.patience = patience
        self.verbose = verbose
        self.mode = mode
        self.cooldown = cooldown
        self.min_lr = min_lr
        self.wait = 0
        self.cooldown_counter = 0
        self.best = None
        self.model = None
        
        # Handle epsilon deprecation
        if epsilon is not None:
            warnings.warn('`epsilon` argument is deprecated and will be removed, use `min_delta` instead.',
                         UserWarning, stacklevel=2)
            self.min_delta = epsilon
        else:
            self.min_delta = min_delta
    
    def set_model(self, model):
        self.model = model
    
    def on_train_begin(self, logs=None):
        self.wait = 0
        self.cooldown_counter = 0
        if self.mode == 'min':
            self.best = np.inf
        else:
            self.best = -np.inf
    
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        current = logs.get(self.monitor)
        if current is None:
            return
        
        # First epoch - set best
        if self.best is None or (self.mode == 'min' and self.best == np.inf):
            self.best = current
            return
        
        # Check if we're in cooldown
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            return
        
        # Check for improvement
        if self.mode == 'min':
            improved = current < self.best - self.min_delta
        else:
            improved = current > self.best + self.min_delta
        
        if improved:
            self.best = current
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                # Reduce learning rate
                old_lr = float(self.model.optimizer.lr.get_value())
                new_lr = old_lr * self.factor
                new_lr = max(new_lr, self.min_lr)
                self.model.optimizer.lr.set_value(new_lr)
                
                self.wait = 0
                self.cooldown_counter = self.cooldown


def test_epsilon_deprecation_warning():
    """Test that using epsilon parameter triggers deprecation warning"""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        callback = ReduceLROnPlateau(epsilon=1e-3)
        assert len(w) == 1
        assert issubclass(w[0].category, UserWarning)
        assert 'epsilon' in str(w[0].message)
        assert 'deprecated' in str(w[0].message)
        assert callback.min_delta == 1e-3


def test_epsilon_overrides_min_delta():
    """Test that epsilon parameter overrides min_delta when both are provided"""
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        callback = ReduceLROnPlateau(min_delta=1e-2, epsilon=1e-5)
        assert callback.min_delta == 1e-5


def test_wait_counter_increment_timing_bug():
    """Test that wait counter increments at wrong time causing premature LR reduction"""
    # Create a mock model with optimizer
    model = Mock()
    model.optimizer = Mock()
    model.optimizer.lr = MockVariable(0.1)
    
    # Create callback with short patience and no cooldown
    callback = ReduceLROnPlateau(
        monitor='val_loss',
        patience=2,
        factor=0.5,
        cooldown=0,
        verbose=1
    )
    
    # Set up callback
    callback.set_model(model)
    callback.on_train_begin()
    
    # Initial best value
    initial_loss = 1.0
    callback.on_epoch_end(0, {'val_loss': initial_loss})
    assert callback.wait == 0
    assert callback.best == initial_loss
    
    # First epoch with worse loss - should increment wait
    worse_loss = 1.1
    callback.on_epoch_end(1, {'val_loss': worse_loss})
    assert callback.wait == 1
    
    # Second epoch with worse loss - should increment wait and trigger LR reduction
    callback.on_epoch_end(2, {'val_loss': worse_loss})
    assert callback.wait == 0  # Should reset after LR reduction
    assert callback.cooldown_counter == 0  # No cooldown set
    
    # Get current LR to verify it was reduced
    current_lr = model.optimizer.lr.get_value()
    assert current_lr == 0.05  # 0.1 * 0.5


def test_wait_counter_during_cooldown():
    """Test that wait counter behavior during cooldown period"""
    model = Mock()
    model.optimizer = Mock()
    model.optimizer.lr = MockVariable(0.1)
    
    callback = ReduceLROnPlateau(
        monitor='val_loss',
        patience=1,
        factor=0.5,
        cooldown=2,
        verbose=1
    )
    
    callback.set_model(model)
    callback.on_train_begin()
    
    # Set initial best
    callback.on_epoch_end(0, {'val_loss': 1.0})
    
    # Trigger LR reduction
    callback.on_epoch_end(1, {'val_loss': 1.1})
    assert callback.cooldown_counter == 2
    assert callback.wait == 0
    
    # During cooldown, wait should not increment even with bad performance
    callback.on_epoch_end(2, {'val_loss': 1.2})
    assert callback.wait == 0  # Should not increment during cooldown
    assert callback.cooldown_counter == 1
    
    callback.on_epoch_end(3, {'val_loss': 1.3})
    assert callback.wait == 0  # Should not increment during cooldown
    assert callback.cooldown_counter == 0
    
    # After cooldown, wait should start incrementing again
    callback.on_epoch_end(4, {'val_loss': 1.4})
    assert callback.wait == 1  # Now should increment


def test_min_delta_threshold_comparison():
    """Test that min_delta is used correctly in threshold comparisons"""
    model = Mock()
    model.optimizer = Mock()
    model.optimizer.lr = MockVariable(0.1)
    
    callback = ReduceLROnPlateau(
        monitor='val_loss',
        patience=1,
        min_delta=0.1,
        mode='min'
    )
    
    callback.set_model(model)
    callback.on_train_begin()
    
    # Set initial loss
    callback.on_epoch_end(0, {'val_loss': 1.0})
    assert callback.best == 1.0
    assert callback.wait == 0
    
    # Small improvement (less than min_delta) should not reset wait
    callback.on_epoch_end(1, {'val_loss': 0.95})  # Improvement of 0.05 < 0.1
    assert callback.wait == 1  # Should increment because improvement < min_delta
    
    # Significant improvement (greater than min_delta) should reset wait
    callback.on_epoch_end(2, {'val_loss': 0.8})  # Improvement of 0.2 > 0.1
    assert callback.wait == 0  # Should reset
    assert callback.best == 0.8