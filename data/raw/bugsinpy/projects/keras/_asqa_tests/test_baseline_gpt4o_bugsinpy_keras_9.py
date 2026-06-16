import unittest

def process_list_block(docstring, starting_point, section_end, leading_spaces, marker):
    ending_point = docstring.find('\n\n', starting_point)
    block = docstring[starting_point:(ending_point - 1 if ending_point > -1 else section_end)]
    docstring_slice = docstring[starting_point:section_end].replace(block, marker)
    docstring = (docstring[:starting_point] + docstring_slice + docstring[section_end:])
    return docstring, block

class TestProcessListBlock(unittest.TestCase):
    def test_block_extraction_with_double_newline(self):
        docstring = """Line 1
  - item 1
  - item 2

Next section"""
        starting_point = 7  # position of '  - item 1'
        section_end = len(docstring)
        leading_spaces = 2
        marker = "<MARKER>"

        processed_docstring, block = process_list_block(docstring, starting_point, section_end, leading_spaces, marker)

        expected_block = "  - item 1\n  - item 2"
        self.assertEqual(block, expected_block)
        self.assertIn(marker, processed_docstring)
        self.assertNotIn(expected_block, processed_docstring)

    def test_block_extraction_without_double_newline(self):
        docstring = """Line 1
  - item 1
  - item 2"""
        starting_point = 7  # position of '  - item 1'
        section_end = len(docstring)
        leading_spaces = 2
        marker = "<MARKER>"

        processed_docstring, block = process_list_block(docstring, starting_point, section_end, leading_spaces, marker)

        expected_block = "  - item 1\n  - item 2"
        self.assertEqual(block, expected_block)
        self.assertIn(marker, processed_docstring)
        self.assertNotIn(expected_block, processed_docstring)

if __name__ == '__main__':
    unittest.main()
