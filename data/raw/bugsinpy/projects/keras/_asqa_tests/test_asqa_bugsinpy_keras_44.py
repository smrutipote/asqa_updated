import pytest
import numpy as np
import tensorflow as tf
from keras.layers import RNN, SimpleRNNCell, Dense
from keras.models import Sequential


def test_rnn_trainable_weights_when_not_trainable():
    """Test that RNN layer correctly handles trainable_weights when trainable=False"""
    # Create an RNN with a SimpleRNNCell
    cell = SimpleRNNCell(units=10)
    rnn_layer = RNN(cell, trainable=True)
    
    # Build the layer with some input shape
    rnn_layer.build(input_shape=(None, 5, 3))
    
    # Initially trainable - should have trainable weights
    initial_trainable_weights = rnn_layer.trainable_weights
    initial_non_trainable_weights = rnn_layer.non_trainable_weights
    
    assert len(initial_trainable_weights) > 0, "RNN should have trainable weights when trainable=True"
    
    # Set trainable to False
    rnn_layer.trainable = False
    
    # After setting trainable=False, trainable_weights should be empty
    # and non_trainable_weights should contain all weights
    trainable_after = rnn_layer.trainable_weights
    non_trainable_after = rnn_layer.non_trainable_weights
    
    assert len(trainable_after) == 0, "RNN should have no trainable weights when trainable=False"
    assert len(non_trainable_after) > 0, "RNN should have non-trainable weights when trainable=False"
    
    # The total number of weights should be preserved
    total_initial = len(initial_trainable_weights) + len(initial_non_trainable_weights)
    total_after = len(trainable_after) + len(non_trainable_after)
    
    assert total_after >= total_initial, "Total weights should be preserved or increased when switching trainable=False"


def test_rnn_weight_distribution_with_nested_layers():
    """Test weight distribution in RNN with complex cell structure"""
    # Create a more complex scenario with nested trainable components
    cell = SimpleRNNCell(units=5)
    rnn_layer = RNN(cell, return_sequences=True, trainable=True)
    
    # Build with input
    rnn_layer.build(input_shape=(None, 3, 4))
    
    # Get initial weight counts
    initial_trainable_count = len(rnn_layer.trainable_weights)
    initial_non_trainable_count = len(rnn_layer.non_trainable_weights)
    
    # Switch to non-trainable
    rnn_layer.trainable = False
    
    final_trainable_count = len(rnn_layer.trainable_weights)
    final_non_trainable_count = len(rnn_layer.non_trainable_weights)
    
    # Critical assertion: when trainable=False, all weights should move to non_trainable
    assert final_trainable_count == 0, f"Expected 0 trainable weights, got {final_trainable_count}"
    assert final_non_trainable_count >= initial_trainable_count, \
        f"Non-trainable weights should include former trainable weights"


def test_rnn_trainable_state_consistency():
    """Test that RNN maintains consistent state when toggling trainable property"""
    cell = SimpleRNNCell(units=8)
    rnn_layer = RNN(cell)
    
    # Build the layer
    rnn_layer.build(input_shape=(None, 10, 6))
    
    # Test multiple state transitions
    states = []
    
    # State 1: trainable=True (default)
    rnn_layer.trainable = True
    states.append({
        'trainable_count': len(rnn_layer.trainable_weights),
        'non_trainable_count': len(rnn_layer.non_trainable_weights)
    })
    
    # State 2: trainable=False
    rnn_layer.trainable = False
    states.append({
        'trainable_count': len(rnn_layer.trainable_weights),
        'non_trainable_count': len(rnn_layer.non_trainable_weights)
    })
    
    # State 3: back to trainable=True
    rnn_layer.trainable = True
    states.append({
        'trainable_count': len(rnn_layer.trainable_weights),
        'non_trainable_count': len(rnn_layer.non_trainable_weights)
    })
    
    # Assertions about state consistency
    assert states[0]['trainable_count'] > 0, "Initial state should have trainable weights"
    assert states[1]['trainable_count'] == 0, "trainable=False should result in 0 trainable weights"
    assert states[2]['trainable_count'] > 0, "Restored trainable=True should have trainable weights again"
    
    # The bug would cause inconsistent weight distribution
    assert states[1]['non_trainable_count'] >= states[0]['trainable_count'], \
        "Non-trainable weights should account for moved trainable weights"