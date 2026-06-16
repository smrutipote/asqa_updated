import unittest
from unittest.mock import Mock, MagicMock
import numpy as np
from keras.utils import Sequence
from keras.engine.training_generator import fit_generator
from keras.models import Sequential
from keras.layers import Dense

class TestSequence(Sequence):
    def __init__(self, x_data, y_data, batch_size=32):
        self.x_data = x_data
        self.y_data = y_data
        self.batch_size = batch_size
    
    def __len__(self):
        return len(self.x_data) // self.batch_size
    
    def __getitem__(self, idx):
        start = idx * self.batch_size
        end = start + self.batch_size
        return self.x_data[start:end], self.y_data[start:end]

class TestFitGeneratorValidationBug(unittest.TestCase):
    def setUp(self):
        # Create a simple model
        self.model = Sequential([
            Dense(10, input_shape=(5,), activation='relu'),
            Dense(1, activation='sigmoid')
        ])
        self.model.compile(optimizer='adam', loss='binary_crossentropy')
        
        # Create training data
        self.train_x = np.random.random((100, 5))
        self.train_y = np.random.randint(0, 2, (100, 1))
        self.train_generator = TestSequence(self.train_x, self.train_y, batch_size=10)
        
        # Create validation data
        self.val_x = np.random.random((50, 5))
        self.val_y = np.random.randint(0, 2, (50, 1))
        self.val_generator = TestSequence(self.val_x, self.val_y, batch_size=10)
    
    def test_validation_data_sequence_used_correctly(self):
        """Test that validation_data Sequence is used instead of training generator"""
        # Mock the iter_sequence_infinite function to track what gets passed
        with unittest.mock.patch('keras.engine.training_generator.iter_sequence_infinite') as mock_iter:
            mock_iter.return_value = iter([(self.val_x[:10], self.val_y[:10])])
            
            try:
                fit_generator(
                    self.model,
                    generator=self.train_generator,
                    steps_per_epoch=5,
                    epochs=1,
                    validation_data=self.val_generator,
                    validation_steps=None,  # Should be auto-calculated
                    verbose=0
                )
                
                # Verify iter_sequence_infinite was called with validation data, not training generator
                mock_iter.assert_called_with(self.val_generator)
                
            except Exception as e:
                # If the bug exists, this might fail due to wrong generator being used
                self.fail(f"fit_generator failed: {e}")
    
    def test_validation_steps_auto_calculation(self):
        """Test that validation_steps is automatically calculated when None"""
        with unittest.mock.patch('keras.engine.training_generator.iter_sequence_infinite') as mock_iter:
            mock_iter.return_value = iter([(self.val_x[:10], self.val_y[:10])] * len(self.val_generator))
            
            # Mock the model's evaluate_generator method to capture validation_steps
            original_evaluate = self.model.evaluate_generator
            captured_steps = None
            
            def mock_evaluate(generator, steps=None, **kwargs):
                nonlocal captured_steps
                captured_steps = steps
                return 0.5  # Mock loss value
            
            self.model.evaluate_generator = mock_evaluate
            
            try:
                fit_generator(
                    self.model,
                    generator=self.train_generator,
                    steps_per_epoch=5,
                    epochs=1,
                    validation_data=self.val_generator,
                    validation_steps=None,
                    verbose=0
                )
                
                # Verify validation_steps was set to len(val_generator)
                self.assertEqual(captured_steps, len(self.val_generator))
                
            except Exception as e:
                self.fail(f"fit_generator failed: {e}")
            finally:
                self.model.evaluate_generator = original_evaluate
    
    def test_explicit_validation_steps_preserved(self):
        """Test that explicitly provided validation_steps is preserved"""
        with unittest.mock.patch('keras.engine.training_generator.iter_sequence_infinite') as mock_iter:
            mock_iter.return_value = iter([(self.val_x[:10], self.val_y[:10])] * 3)
            
            # Mock the model's evaluate_generator method to capture validation_steps
            original_evaluate = self.model.evaluate_generator
            captured_steps = None
            
            def mock_evaluate(generator, steps=None, **kwargs):
                nonlocal captured_steps
                captured_steps = steps
                return 0.5  # Mock loss value
            
            self.model.evaluate_generator = mock_evaluate
            
            try:
                fit_generator(
                    self.model,
                    generator=self.train_generator,
                    steps_per_epoch=5,
                    epochs=1,
                    validation_data=self.val_generator,
                    validation_steps=3,  # Explicit value
                    verbose=0
                )
                
                # Verify explicit validation_steps was preserved
                self.assertEqual(captured_steps, 3)
                
            except Exception as e:
                self.fail(f"fit_generator failed: {e}")
            finally:
                self.model.evaluate_generator = original_evaluate

if __name__ == '__main__':
    unittest.main()