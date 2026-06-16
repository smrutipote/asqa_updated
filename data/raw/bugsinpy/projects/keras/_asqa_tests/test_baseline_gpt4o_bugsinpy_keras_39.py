import time
import io
import sys
import unittest

from keras.utils.generic_utils import Progbar

class TestProgbar(unittest.TestCase):
    def test_progbar_update_with_none_target(self):
        # Create a Progbar with target=None
        progbar = Progbar(target=None, verbose=1, interval=0.1)

        # Capture stdout to test output
        captured_output = io.StringIO()
        sys.stdout = captured_output

        # First update should print progress
        progbar.update(0)
        output_first = captured_output.getvalue()

        # Clear output
        captured_output.truncate(0)
        captured_output.seek(0)

        # Immediately update again with current < target (target is None)
        # Before the patch, this would raise TypeError due to comparison with None
        try:
            progbar.update(0)
            no_exception = True
        except TypeError:
            no_exception = False

        sys.stdout = sys.__stdout__

        self.assertTrue(no_exception, "Progbar.update raised TypeError when target is None")
        self.assertIn("0/None", output_first, "Progbar did not print expected output on first update")

if __name__ == '__main__':
    unittest.main()
