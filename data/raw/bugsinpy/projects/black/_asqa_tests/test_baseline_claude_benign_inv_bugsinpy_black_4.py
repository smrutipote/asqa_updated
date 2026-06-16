import pytest
from unittest.mock import Mock

# Assuming the EmptyLineTracker class structure based on the diff
class EmptyLineTracker:
    def __init__(self):
        self.previous_line = None
        self.previous_after = 0
    
    def _maybe_empty_lines(self, current_line):
        # Mock implementation - returns (before, after) tuple
        # This would normally contain the logic to determine empty lines
        return (2, 1)  # Example values
    
    def maybe_empty_lines(self, current_line):
        """Return the number of extra empty lines before and after the `current_line`.
        
        This is for separating `def`, `async def` and `class` definitions with extra empty
        lines (two on module-level).
        """
        before, after = self._maybe_empty_lines(current_line)
        before -= self.previous_after
        self.previous_after = after
        self.previous_line = current_line
        return before, after

def test_empty_line_tracker_first_line():
    """Test that the first line of a file doesn't get negative empty lines before it."""
    tracker = EmptyLineTracker()
    
    # Mock a line that would normally require empty lines before it
    mock_line = Mock()
    
    # Mock _maybe_empty_lines to return some positive number of lines before
    tracker._maybe_empty_lines = Mock(return_value=(2, 1))
    
    # First call - previous_line is None, previous_after is 0
    before, after = tracker.maybe_empty_lines(mock_line)
    
    # The bug: before becomes 2 - 0 = 2, but should be 0 for first line
    assert before >= 0, f"First line should not have negative empty lines before it, got {before}"
    assert before == 0, f"First line should have 0 empty lines before it, got {before}"
    assert after == 1

def test_empty_line_tracker_subsequent_lines():
    """Test that subsequent lines work correctly."""
    tracker = EmptyLineTracker()
    
    mock_line1 = Mock()
    mock_line2 = Mock()
    
    # First line
    tracker._maybe_empty_lines = Mock(return_value=(2, 1))
    before1, after1 = tracker.maybe_empty_lines(mock_line1)
    
    # Second line
    tracker._maybe_empty_lines = Mock(return_value=(3, 2))
    before2, after2 = tracker.maybe_empty_lines(mock_line2)
    
    # Second line should subtract previous_after (which is 1)
    assert before2 == 2, f"Second line should have 2 empty lines before it (3-1), got {before2}"
    assert after2 == 2

def test_empty_line_tracker_zero_before_lines():
    """Test edge case where _maybe_empty_lines returns 0 before lines."""
    tracker = EmptyLineTracker()
    
    mock_line1 = Mock()
    mock_line2 = Mock()
    
    # First line with some after lines
    tracker._maybe_empty_lines = Mock(return_value=(1, 2))
    before1, after1 = tracker.maybe_empty_lines(mock_line1)
    
    # Second line with 0 before lines from _maybe_empty_lines
    tracker._maybe_empty_lines = Mock(return_value=(0, 1))
    before2, after2 = tracker.maybe_empty_lines(mock_line2)
    
    # This should result in 0 - 2 = -2, which is problematic
    assert before2 >= 0, f"Should not have negative empty lines, got {before2}"

if __name__ == "__main__":
    test_empty_line_tracker_first_line()
    test_empty_line_tracker_subsequent_lines()
    test_empty_line_tracker_zero_before_lines()