import pytest
import time
from keras.utils.generic_utils import Progbar


def test_progbar_with_none_target_no_crash():
    """Test that Progbar doesn't crash when target is None and current is updated"""
    # Create a progress bar with target=None
    progbar = Progbar(target=None, verbose=1, interval=0.01)
    
    # This should not raise an exception
    progbar.update(5)
    progbar.update(10)
    progbar.update(15)


def test_progbar_with_none_target_forced_update():
    """Test that Progbar handles forced updates correctly when target is None"""
    progbar = Progbar(target=None, verbose=1, interval=1.0)  # Long interval
    
    # Force update should work even with None target
    progbar.update(5, force=True)
    progbar.update(10, force=True)


def test_progbar_none_target_comparison_bug():
    """Test that exposes the bug where None < current raises TypeError"""
    progbar = Progbar(target=None, verbose=1, interval=0.001)
    
    # Set up conditions that would trigger the problematic comparison
    # - not force (default)
    # - (now - self.last_update) >= self.interval (by waiting)
    # - current < self.target would fail when target is None
    
    progbar.update(1)
    time.sleep(0.002)  # Ensure interval has passed
    
    # This update should trigger the bug in the original code
    # because it tries to compare current < None
    progbar.update(5)


def test_progbar_none_target_multiple_updates():
    """Test multiple rapid updates with None target"""
    progbar = Progbar(target=None, verbose=1, interval=0.01)
    
    # Rapid updates that would trigger the condition check
    for i in range(10):
        progbar.update(i)
        if i % 3 == 0:
            time.sleep(0.011)  # Occasionally exceed interval


def test_progbar_none_target_vs_numeric_target():
    """Test that None target behaves differently from numeric target"""
    progbar_none = Progbar(target=None, verbose=1, interval=0.01)
    progbar_numeric = Progbar(target=100, verbose=1, interval=0.01)
    
    # Both should handle updates without crashing
    progbar_none.update(50)
    progbar_numeric.update(50)
    
    # The None target version should not have the same early return behavior
    progbar_none.update(75)
    progbar_numeric.update(75)