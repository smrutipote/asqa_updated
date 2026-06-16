import numpy as np
import tensorflow as tf
from keras.layers import RNN, SimpleRNNCell, Dense
from keras.models import Sequential
import pytest


class TestRNNWeightProperties:
    def test_trainable_weights_when_trainable_false(self):
        """Test that trainable_weights returns empty list when trainable=False"""
        cell = SimpleRNNCell(10)
        rnn = RNN(cell, trainable=False)
        
        # Build the layer
        rnn.build((None, 5, 3))
        
        # When trainable=False, trainable_weights should be empty
        assert rnn.trainable_weights == []
        
    def test_non_trainable_weights_when_trainable_false(self):
        """Test that non_trainable_weights returns all weights when trainable=False"""
        cell = SimpleRNNCell(10)
        rnn = RNN(cell, trainable=False)
        
        # Build the layer
        rnn.build((None, 5, 3))
        
        # When trainable=False, non_trainable_weights should contain all weights
        all_weights = rnn.cell.weights
        non_trainable = rnn.non_trainable_weights
        
        assert len(non_trainable) == len(all_weights)
        assert all(w in non_trainable for w in all_weights)
        
    def test_trainable_weights_when_trainable_true(self):
        """Test that trainable_weights works correctly when trainable=True"""
        cell = SimpleRNNCell(10)
        rnn = RNN(cell, trainable=True)
        
        # Build the layer
        rnn.build((None, 5, 3))
        
        # When trainable=True, should return cell's trainable weights
        expected = rnn.cell.trainable_weights
        actual = rnn.trainable_weights
        
        assert actual == expected
        assert len(actual) > 0  # Should have some trainable weights
        
    def test_non_trainable_weights_when_trainable_true(self):
        """Test that non_trainable_weights works correctly when trainable=True"""
        cell = SimpleRNNCell(10)
        rnn = RNN(cell, trainable=True)
        
        # Build the layer
        rnn.build((None, 5, 3))
        
        # When trainable=True, should return cell's non_trainable weights
        expected = rnn.cell.non_trainable_weights
        actual = rnn.non_trainable_weights
        
        assert actual == expected
        
    def test_weight_consistency(self):
        """Test that trainable + non_trainable weights equals total weights"""
        cell = SimpleRNNCell(10)
        
        # Test with trainable=True
        rnn_trainable = RNN(cell, trainable=True)
        rnn_trainable.build((None, 5, 3))
        
        trainable = rnn_trainable.trainable_weights
        non_trainable = rnn_trainable.non_trainable_weights
        total_weights = rnn_trainable.cell.weights
        
        combined = trainable + non_trainable
        assert len(combined) == len(total_weights)
        
        # Test with trainable=False
        rnn_non_trainable = RNN(cell, trainable=False)
        rnn_non_trainable.build((None, 5, 3))
        
        trainable_false = rnn_non_trainable.trainable_weights
        non_trainable_false = rnn_non_trainable.non_trainable_weights
        
        assert len(trainable_false) == 0
        assert len(non_trainable_false) == len(total_weights)
        
    def test_gradient_flow_with_trainable_false(self):
        """Test that gradients don't flow when trainable=False"""
        # Create a simple model with RNN
        model = Sequential([
            RNN(SimpleRNNCell(5), trainable=False, input_shape=(10, 3)),
            Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mse')
        
        # Get initial weights
        initial_rnn_weights = [w.numpy().copy() for w in model.layers[0].weights]
        
        # Train for one step
        x = np.random.random((32, 10, 3))
        y = np.random.random((32, 1))
        
        model.fit(x, y, epochs=1, verbose=0)
        
        # RNN weights should not have changed
        final_rnn_weights = [w.numpy() for w in model.layers[0].weights]
        
        for initial, final in zip(initial_rnn_weights, final_rnn_weights):
            np.testing.assert_array_equal(initial, final)
            
    def test_no_cell_case(self):
        """Test behavior when cell is not a Layer instance"""
        # This tests the edge case where cell might not be a Layer
        rnn = RNN(None)  # This might not be realistic but tests the code path
        
        assert rnn.trainable_weights == []
        assert rnn.non_trainable_weights == []


if __name__ == '__main__':
    test = TestRNNWeightProperties()
    test.test_trainable_weights_when_trainable_false()
    test.test_non_trainable_weights_when_trainable_false()
    test.test_trainable_weights_when_trainable_true()
    test.test_non_trainable_weights_when_trainable_true()
    test.test_weight_consistency()
    test.test_gradient_flow_with_trainable_false()
    test.test_no_cell_case()
    print("All tests passed!")