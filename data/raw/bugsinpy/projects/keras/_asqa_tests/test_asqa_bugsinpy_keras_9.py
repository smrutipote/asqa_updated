import pytest

def count_leading_spaces(s):
    """Count leading spaces in a string."""
    count = 0
    for char in s:
        if char == ' ':
            count += 1
        else:
            break
    return count

def process_list_block(docstring, starting_point, section_end,
                       leading_spaces, marker):
    ending_point = docstring.find('\n\n', starting_point)
    block = docstring[starting_point:(ending_point - 1 if ending_point > -1 else
                                      section_end)]
    # Place marker for later reinjection.
    docstring_slice = docstring[starting_point:section_end].replace(block, marker)
    docstring = (docstring[:starting_point]
                + docstring_slice
                + docstring[section_end:])
    return docstring, block

def test_process_list_block_with_no_double_newline():
    """Test when ending_point is -1 (no double newline found)."""
    docstring = "Some text\nList item 1\nList item 2\nMore text"
    starting_point = 10  # Start at "List item 1"
    section_end = 30     # End at "More text"
    leading_spaces = 0
    marker = "MARKER"
    
    result_docstring, block = process_list_block(
        docstring, starting_point, section_end, leading_spaces, marker
    )
    
    # The block should be extracted from starting_point to section_end
    expected_block = "List item 1\nList item 2"
    assert block == expected_block
    
    # The docstring should have the block replaced with marker
    expected_docstring = "Some text\nMARKER\nMore text"
    assert result_docstring == expected_docstring

def test_process_list_block_with_double_newline():
    """Test when ending_point is found (double newline exists)."""
    docstring = "Some text\nList item 1\nList item 2\n\nMore text after"
    starting_point = 10  # Start at "List item 1"
    section_end = 40     # End beyond the double newline
    leading_spaces = 0
    marker = "MARKER"
    
    result_docstring, block = process_list_block(
        docstring, starting_point, section_end, leading_spaces, marker
    )
    
    # The block should be extracted from starting_point to ending_point-1
    expected_block = "List item 1\nList item 2\n"
    assert block == expected_block

def test_process_list_block_edge_case_ending_point_zero():
    """Test edge case where ending_point could be 0."""
    docstring = "\n\nList item 1\nList item 2\nMore text"
    starting_point = 2   # Start after the double newline
    section_end = 25     # End at "More text"
    leading_spaces = 0
    marker = "MARKER"
    
    result_docstring, block = process_list_block(
        docstring, starting_point, section_end, leading_spaces, marker
    )
    
    # Since find returns 0 (which is > -1), it should use ending_point - 1
    # This exposes the bug: ending_point - 1 = -1, causing incorrect slicing
    expected_block = "List item 1\nList item 2\nMor"
    assert block == expected_block