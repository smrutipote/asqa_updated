import sys
import unittest
from keras.preprocessing import text

class TestTextToWordSequence(unittest.TestCase):
    def test_text_to_word_sequence_basic(self):
        input_text = "Hello, world! This is a test."
        expected = ['hello', 'world', 'this', 'is', 'a', 'test']
        result = text.text_to_word_sequence(input_text, filters='!,.', lower=True, split=' ')
        self.assertEqual(result, expected)

    def test_text_to_word_sequence_split_length_greater_than_one(self):
        # Test with split string longer than 1
        input_text = "Hello, world! This is a test."
        expected = ['hello', 'world', 'this', 'is', 'a', 'test']
        # Use split as two spaces
        result = text.text_to_word_sequence(input_text, filters='!,.', lower=True, split='  ')
        # Because split is '  ', the split will not work as expected, so test that it returns the whole string
        self.assertEqual(result, [input_text.lower()])

    def test_text_to_word_sequence_non_ascii_filters(self):
        # Test with unicode filters and split
        input_text = u"Hello—world!"
        # — is an em dash
        filters = u'!\u2014'
        expected = ['hello', 'world']
        result = text.text_to_word_sequence(input_text, filters=filters, lower=True, split=' ')
        self.assertEqual(result, expected)

    def test_text_to_word_sequence_python2_unicode(self):
        # This test is only relevant for Python 2
        if sys.version_info >= (3,):
            self.skipTest("Python 3 environment")
        input_text = u"Hello, world!"
        expected = ['hello', 'world']
        result = text.text_to_word_sequence(input_text, filters='!,', lower=True, split=' ')
        self.assertEqual(result, expected)

if __name__ == '__main__':
    unittest.main()
