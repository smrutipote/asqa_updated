import pytest
import sys
import os

# Add the project root to Python path to find black module
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from black import EmptyLineTracker, Line
from blib2to3.pytree import Node, Leaf


def create_mock_line(line_type="simple_stmt", depth=0, is_class=False, is_def=False):
    """Create a mock Line object for testing"""
    # Create a simple leaf node
    leaf = Leaf(1, "test")  # token type 1 is NAME
    node = Node(256, [leaf])  # 256 is simple_stmt
    
    line = Line()
    line.append(leaf)
    line.depth = depth
    line.is_class = is_class
    line.is_def = is_def
    return line


def test_empty_line_tracker_at_file_beginning():
    """Test that EmptyLineTracker doesn't insert negative empty lines at file start"""
    tracker = EmptyLineTracker()
    
    # Create a line that would normally require empty lines before it
    class_line = create_mock_line(is_class=True, depth=0)
    
    # This should be the first line processed (previous_line is None)
    # The bug causes before to become negative when previous_after > before
    tracker.previous_after = 2  # Simulate previous line wanting 2 empty lines after
    
    before, after = tracker.maybe_empty_lines(class_line)
    
    # At the beginning of file, before should never be negative
    # The bug would cause before to be negative due to unconditional subtraction
    assert before >= 0, f"Empty lines before should not be negative at file start, got {before}"


def test_empty_line_tracker_negative_before_calculation():
    """Test specific case where before becomes negative due to unconditional subtraction"""
    tracker = EmptyLineTracker()
    
    # Set up scenario where previous_after > calculated before value
    tracker.previous_after = 3
    tracker.previous_line = None  # This is key - we're at file beginning
    
    # Create a simple statement that normally wouldn't need empty lines before
    simple_line = create_mock_line(depth=0)
    
    before, after = tracker.maybe_empty_lines(simple_line)
    
    # The bug causes before to be calculated as (0 - 3) = -3
    # This should never happen - empty lines before should be non-negative
    assert before >= 0, f"Before calculation resulted in negative value: {before}"


def test_empty_line_tracker_file_start_with_function():
    """Test function definition at start of file doesn't get negative empty lines"""
    tracker = EmptyLineTracker()
    
    # Simulate a function definition at the very start of the file
    func_line = create_mock_line(is_def=True, depth=0)
    
    # Set previous_after to a value that would cause negative before
    tracker.previous_after = 1
    tracker.previous_line = None
    
    before, after = tracker.maybe_empty_lines(func_line)
    
    # Should not be negative even though previous_after would be subtracted
    assert before >= 0, f"Function at file start got negative empty lines before: {before}"
    assert before == 0, f"Function at file start should have 0 empty lines before, got {before}"