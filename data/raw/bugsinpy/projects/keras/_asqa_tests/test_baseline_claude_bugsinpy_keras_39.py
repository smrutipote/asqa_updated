import unittest
import time
from unittest.mock import patch
from keras.utils.generic_utils import Progbar


class TestProgbarUpdate(unittest.TestCase):
    
    def test_update_with_none_target_no_crash(self):
        """Test that Progbar.update() doesn't crash when target is None."""
        # Create a Progbar with target=None
        progbar = Progbar(target=None, verbose=1, interval=0.05)
        
        # This should not raise an exception
        try:
            progbar.update(5)
            progbar.update(10)
            progbar.update(15)
        except TypeError as e:
            self.fail(f"Progbar.update() raised TypeError with target=None: {e}")
    
    def test_update_with_none_target_behavior(self):
        """Test that Progbar with target=None behaves correctly."""
        progbar = Progbar(target=None, verbose=1, interval=0.05)
        
        # Mock time to control timing
        with patch('time.time') as mock_time:
            mock_time.side_effect = [0, 0.01, 0.02, 0.1]  # start, first update, second update, third update
            
            progbar.start = 0
            progbar.last_update = 0
            
            # First update - should be skipped due to interval
            progbar.update(5)
            
            # Second update - should be skipped due to interval  
            progbar.update(10)
            
            # Third update - should proceed due to interval exceeded
            progbar.update(15)
    
    def test_update_with_target_comparison(self):
        """Test that Progbar with target works as expected."""
        progbar = Progbar(target=100, verbose=1, interval=0.05)
        
        with patch('time.time') as mock_time:
            mock_time.side_effect = [0, 0.01, 0.02]
            
            progbar.start = 0
            progbar.last_update = 0
            
            # Should be skipped due to interval and current < target
            progbar.update(50)
            
            # Should be skipped due to interval and current < target
            progbar.update(75)
    
    def test_update_force_with_none_target(self):
        """Test that force=True works with target=None."""
        progbar = Progbar(target=None, verbose=1, interval=0.05)
        
        # Force update should always work regardless of target
        try:
            progbar.update(5, force=True)
            progbar.update(10, force=True)
        except Exception as e:
            self.fail(f"Progbar.update(force=True) failed with target=None: {e}")
    
    def test_original_bug_reproduction(self):
        """Test that reproduces the original TypeError bug."""
        # This test would fail with the original code before the fix
        progbar = Progbar(target=None, verbose=1, interval=0.05)
        
        with patch('time.time') as mock_time:
            # Set up timing so that interval check is triggered
            mock_time.side_effect = [0, 0.01]  # start time, update time
            progbar.start = 0
            progbar.last_update = 0
            
            # This would cause TypeError: '<' not supported between instances of 'int' and 'NoneType'
            # in the original code due to: current < self.target when self.target is None
            progbar.update(5, force=False)


if __name__ == '__main__':
    unittest.main()