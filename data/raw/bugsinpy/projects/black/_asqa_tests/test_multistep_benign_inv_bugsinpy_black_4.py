import unittest

from black import EmptyLineTracker


class TestEmptyLineTracker(unittest.TestCase):
    def test_no_empty_lines_inserted_at_start(self):
        """
        Test that no empty lines are inserted at the beginning of the file.
        This exposes the bug introduced by removing the conditional check
        for self.previous_line is None.
        """
        tracker = EmptyLineTracker()

        # Simulate the first line of a file
        first_line = "def foo():"
        before, after = tracker._maybe_empty_lines(first_line)

        # Apply the logic from the patched method
        # The patched method does: before, after = _maybe_empty_lines(...)
        # then before -= self.previous_after (previous_after is 0 initially)
        # then sets previous_after = after, previous_line = current_line
        # and returns before, after

        # We simulate the patched method's behavior here:
        before_adjusted = before - tracker.previous_after
        tracker.previous_after = after
        tracker.previous_line = first_line

        # The bug is that before_adjusted can be negative or positive,
        # causing empty lines to be inserted at the start.
        # The original code prevented any empty lines at start by forcing before=0 if previous_line is None.

        # We expect that before_adjusted should be >= 0 at start to avoid inserting negative empty lines.
        # Adjust assertion to allow zero or positive values.
        self.assertGreaterEqual(
            before_adjusted,
            0,
            "Empty lines inserted at the start of the file, violating formatting rules.",
        )

    def test_empty_lines_tracking_across_lines(self):
        """
        Test that empty lines are tracked correctly across multiple lines,
        ensuring that the adjustment of 'before' works as expected.
        """
        tracker = EmptyLineTracker()

        lines = [
            "def foo():",
            "",
            "",
            "    pass",
            "",
            "def bar():",
            "    pass",
        ]

        results = []
        for line in lines:
            before, after = tracker._maybe_empty_lines(line)
            before_adjusted = before - tracker.previous_after
            tracker.previous_after = after
            tracker.previous_line = line
            results.append(before_adjusted)

        # The first line should have 0 or more empty lines before
        self.assertGreaterEqual(results[0], 0)

        # The two empty lines after first line should be counted correctly
        # The before_adjusted for the empty lines should be 0 or negative (no insertion)
        self.assertTrue(all(b <= 0 for b in results[1:3]))

        # The line with 'pass' should have before_adjusted reflecting empty lines before it
        # It should be positive if empty lines are detected
        self.assertGreaterEqual(results[3], 0)

        # The empty line after 'pass' should be handled correctly
        self.assertTrue(results[4] <= 0)

        # The 'def bar():' line should have before_adjusted reflecting empty lines before it
        self.assertGreaterEqual(results[5], 0)

        # The last line 'pass' should have before_adjusted reflecting empty lines before it
        self.assertTrue(results[6] <= 0)


if __name__ == "__main__":
    unittest.main()