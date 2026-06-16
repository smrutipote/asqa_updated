import numpy as np
import tensorflow as tf
from keras.layers import LSTM, Dense, Input
from keras.layers.wrappers import Bidirectional
from keras.models import Model
from keras import backend as K
import pytest


class TestBidirectionalUpdatesAndLosses:
    def test_get_updates_for_method(self):
        """Test that get_updates_for method works correctly for Bidirectional layer."""
        # Create a simple bidirectional LSTM layer
        input_layer = Input(shape=(10, 32))
        bidirectional_layer = Bidirectional(LSTM(16, return_sequences=True))
        
        # Build the layer
        output = bidirectional_layer(input_layer)
        
        # Test get_updates_for method exists and is callable
        dummy_inputs = tf.random.normal((1, 10, 32))
        updates = bidirectional_layer.get_updates_for(dummy_inputs)
        
        # Should return a list (even if empty)
        assert isinstance(updates, list)
        
    def test_get_losses_for_method(self):
        """Test that get_losses_for method works correctly for Bidirectional layer."""
        # Create a simple bidirectional LSTM layer
        input_layer = Input(shape=(10, 32))
        bidirectional_layer = Bidirectional(LSTM(16, return_sequences=True))
        
        # Build the layer
        output = bidirectional_layer(input_layer)
        
        # Test get_losses_for method exists and is callable
        dummy_inputs = tf.random.normal((1, 10, 32))
        losses = bidirectional_layer.get_losses_for(dummy_inputs)
        
        # Should return a list (even if empty)
        assert isinstance(losses, list)
        
    def test_super_call_inheritance_bug(self):
        """Test that demonstrates the inheritance bug in super() calls."""
        # Create a bidirectional layer
        input_layer = Input(shape=(10, 32))
        bidirectional_layer = Bidirectional(LSTM(16))
        
        # Build the layer
        output = bidirectional_layer(input_layer)
        
        # This should not raise an AttributeError
        # The bug is that super(Wrapper, self) skips the Wrapper class
        # and goes directly to Layer, but Bidirectional inherits from Wrapper
        dummy_inputs = tf.random.normal((1, 10, 32))
        
        try:
            updates = bidirectional_layer.get_updates_for(dummy_inputs)
            losses = bidirectional_layer.get_losses_for(dummy_inputs)
            # If we get here without exception, the methods work
            assert True
        except AttributeError as e:
            # This would indicate the super() call is incorrect
            pytest.fail(f"AttributeError raised due to incorrect super() call: {e}")
            
    def test_method_resolution_order(self):
        """Test that the MRO is correctly followed in super() calls."""
        bidirectional_layer = Bidirectional(LSTM(16))
        
        # Check the MRO to understand the inheritance chain
        mro = Bidirectional.__mro__
        
        # Bidirectional -> Wrapper -> Layer -> ...
        assert mro[0] == Bidirectional
        # The next class should be Wrapper, not Layer
        # This test helps verify the super() call issue
        
        # Verify that calling super(Wrapper, self) from Bidirectional context
        # would skip Wrapper and go to Layer, which is incorrect
        input_layer = Input(shape=(10, 32))
        output = bidirectional_layer(input_layer)
        
        dummy_inputs = tf.random.normal((1, 10, 32))
        
        # These calls should work without issues
        updates = bidirectional_layer.get_updates_for(dummy_inputs)
        losses = bidirectional_layer.get_losses_for(dummy_inputs)
        
        assert isinstance(updates, list)
        assert isinstance(losses, list)


if __name__ == '__main__':
    test_instance = TestBidirectionalUpdatesAndLosses()
    test_instance.test_get_updates_for_method()
    test_instance.test_get_losses_for_method()
    test_instance.test_super_call_inheritance_bug()
    test_instance.test_method_resolution_order()
    print("All tests passed!")