import numpy as np
import tensorflow as tf
from keras.layers import LSTM, GRU, SimpleRNN
from keras.layers.recurrent import StackedRNNCells
from keras.models import Sequential
from keras import Input
import pytest


class TestStackedRNNCells:
    def test_stacked_rnn_cells_build_shape_preservation(self):
        """Test that StackedRNNCells preserves correct input shape during build."""
        # Create individual RNN cells
        cell1 = LSTM(64, return_sequences=True)
        cell2 = LSTM(32, return_sequences=True)
        cell3 = LSTM(16)
        
        # Create stacked cells
        stacked_cells = StackedRNNCells([cell1, cell2, cell3])
        
        # Define input shape: (batch_size, timesteps, features)
        batch_size = 10
        timesteps = 20
        features = 50
        input_shape = (batch_size, timesteps, features)
        
        # Build the stacked cells
        stacked_cells.build(input_shape)
        
        # Verify that each cell was built with correct input shape
        # Cell 1 should receive (batch_size, timesteps, features)
        assert cell1.built, "First cell should be built"
        
        # Cell 2 should receive (batch_size, timesteps, 64) - output from cell1
        # Cell 3 should receive (batch_size, timesteps, 32) - output from cell2
        
        # Test actual forward pass to ensure shapes work correctly
        inputs = tf.random.normal((batch_size, timesteps, features))
        
        try:
            output = stacked_cells(inputs)
            # Should succeed without shape errors
            assert output.shape[-1] == 16, f"Expected output dim 16, got {output.shape[-1]}"
        except Exception as e:
            pytest.fail(f"Forward pass failed with error: {e}")
    
    def test_stacked_rnn_cells_with_different_state_sizes(self):
        """Test stacked cells with different state size configurations."""
        # Test with cells that have tuple state_size
        lstm_cell = LSTM(32, return_sequences=True)
        gru_cell = GRU(16, return_sequences=True)
        simple_cell = SimpleRNN(8)
        
        stacked_cells = StackedRNNCells([lstm_cell, gru_cell, simple_cell])
        
        batch_size = 5
        timesteps = 10
        features = 20
        input_shape = (batch_size, timesteps, features)
        
        stacked_cells.build(input_shape)
        
        inputs = tf.random.normal((batch_size, timesteps, features))
        output = stacked_cells(inputs)
        
        assert output.shape[-1] == 8, f"Expected final output dim 8, got {output.shape[-1]}"
    
    def test_sequential_model_with_stacked_cells(self):
        """Test that stacked cells work correctly in a Sequential model."""
        model = Sequential([
            Input(shape=(15, 25)),  # (timesteps, features)
            StackedRNNCells([
                LSTM(40, return_sequences=True),
                LSTM(20, return_sequences=True),
                LSTM(10)
            ])
        ])
        
        # Compile and test
        model.compile(optimizer='adam', loss='mse')
        
        # Test with sample data
        batch_size = 8
        x = np.random.random((batch_size, 15, 25))
        y = np.random.random((batch_size, 10))
        
        # This should work without shape errors
        try:
            model.fit(x, y, epochs=1, verbose=0)
        except Exception as e:
            pytest.fail(f"Model training failed: {e}")
    
    def test_shape_error_reproduction(self):
        """Test that reproduces the specific shape error from the bug."""
        # This test specifically targets the bug where input_shape loses timestep dimension
        cell1 = LSTM(32, return_sequences=True)
        cell2 = LSTM(16)
        
        stacked_cells = StackedRNNCells([cell1, cell2])
        
        # Input shape with 3 dimensions: (batch, timesteps, features)
        input_shape = (None, 10, 50)
        
        # Build should preserve timestep dimension for intermediate cells
        stacked_cells.build(input_shape)
        
        # Create actual input tensor
        inputs = tf.random.normal((4, 10, 50))
        
        # This should work - if bug exists, will fail with shape mismatch
        try:
            output = stacked_cells(inputs)
            assert len(output.shape) == 2, "Final output should be 2D (batch, features)"
            assert output.shape[-1] == 16, "Final output should have 16 features"
        except tf.errors.InvalidArgumentError as e:
            if "Incompatible shapes" in str(e) or "dimension" in str(e).lower():
                pytest.fail(f"Shape error detected - bug reproduced: {e}")
            else:
                raise


if __name__ == "__main__":
    test_instance = TestStackedRNNCells()
    test_instance.test_stacked_rnn_cells_build_shape_preservation()
    test_instance.test_stacked_rnn_cells_with_different_state_sizes()
    test_instance.test_sequential_model_with_stacked_cells()
    test_instance.test_shape_error_reproduction()
    print("All tests passed!")