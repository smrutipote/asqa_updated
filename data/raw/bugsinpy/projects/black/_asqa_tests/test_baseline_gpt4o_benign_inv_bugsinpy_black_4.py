import unittest

class EmptyLineTracker:
    def __init__(self):
        self.previous_after = 0
        self.previous_line = None

    def _maybe_empty_lines(self, current_line):
        # Dummy implementation for testing
        # Let's say it returns (before, after) empty lines counts
        # For testing, we simulate some values
        if current_line == 1:
            return 2, 3
        elif current_line == 2:
            return 1, 1
        else:
            return 0, 0

    def track(self, current_line):
        before, after = self._maybe_empty_lines(current_line)
        before -= self.previous_after
        self.previous_after = after
        self.previous_line = current_line
        return before, after

class TestEmptyLineTracker(unittest.TestCase):
    def test_track_first_line(self):
        tracker = EmptyLineTracker()
        before, after = tracker.track(1)
        # For first line, before should be 2 - 0 = 2
        self.assertEqual(before, 2)
        self.assertEqual(after, 3)

    def test_track_second_line(self):
        tracker = EmptyLineTracker()
        tracker.track(1)  # initialize previous_after = 3
        before, after = tracker.track(2)
        # before = 1 - previous_after(3) = -2
        self.assertEqual(before, -2)
        self.assertEqual(after, 1)

    def test_track_third_line(self):
        tracker = EmptyLineTracker()
        tracker.track(1)  # previous_after = 3
        tracker.track(2)  # previous_after = 1
        before, after = tracker.track(3)
        # before = 0 - previous_after(1) = -1
        self.assertEqual(before, -1)
        self.assertEqual(after, 0)

if __name__ == '__main__':
    unittest.main()
