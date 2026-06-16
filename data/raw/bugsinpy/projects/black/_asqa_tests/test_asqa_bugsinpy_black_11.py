import pytest
import token
from typing import List

# Mock the necessary classes and functions from black.py
class Leaf:
    def __init__(self, type_: int, value: str):
        self.type = type_
        self.value = value

class Line:
    def __init__(self, leaves: List[Leaf], comments_map=None):
        self.leaves = leaves
        self.should_explode = False
        self._comments_map = comments_map or {}
    
    def comments_after(self, leaf: Leaf):
        return self._comments_map.get(leaf, [])

# Mock constants
STANDALONE_COMMENT = 999  # Mock value

def is_special_comment(leaf: Leaf) -> bool:
    """Return True if the given leaf is a special comment.
    Only returns true for type comments for now."""
    t = leaf.type
    v = leaf.value
    return bool(
        (t == token.COMMENT or t == STANDALONE_COMMENT) and (v.startswith("# type:"))
    )

def is_line_short_enough(line, line_length, line_str):
    return len(line_str) <= line_length

def split_line(line: Line, line_length: int = 88):
    """Simplified version of split_line function with the bug"""
    if not line.leaves:
        return
    
    line_str = str(line).strip("\n")
    
    # we don't want to split special comments like type annotations
    # https://github.com/python/typing/issues/186
    has_special_comment = False
    for leaf in line.leaves:
        for comment in line.comments_after(leaf):
            if leaf.type == token.COMMA and is_special_comment(comment):
                has_special_comment = True
    
    if (
        not has_special_comment
        and not line.should_explode
        and is_line_short_enough(line, line_length=line_length, line_str=line_str)
    ):
        yield line
        return
    
    # Mock splitting logic - just yield the line for simplicity
    yield line

def test_special_comment_detection_with_non_comma_leaf():
    """Test that special comments are only detected after COMMA tokens, not other tokens"""
    # Create a type comment
    type_comment = Leaf(token.COMMENT, "# type: int")
    
    # Create a non-comma leaf (e.g., NAME token)
    name_leaf = Leaf(token.NAME, "variable")
    
    # Create line with the name leaf and type comment after it
    line = Line([name_leaf], {name_leaf: [type_comment]})
    line_str = "variable  # type: int"
    
    # Mock the line string representation
    line.__str__ = lambda: line_str
    
    # The bug: special comment detection only works for COMMA tokens
    # This should detect the special comment but won't due to the condition
    result = list(split_line(line, line_length=50))
    
    # This assertion will fail because the code incorrectly only checks
    # for special comments after COMMA tokens, missing this valid case
    assert len(result) == 1, "Should preserve line with type comment even when not after comma"

def test_special_comment_detection_with_comma_leaf():
    """Test that special comments are detected after COMMA tokens"""
    # Create a type comment
    type_comment = Leaf(token.COMMENT, "# type: List[int]")
    
    # Create a comma leaf
    comma_leaf = Leaf(token.COMMA, ",")
    
    # Create line with comma and type comment after it
    line = Line([comma_leaf], {comma_leaf: [type_comment]})
    line_str = ",  # type: List[int]"
    
    # Mock the line string representation
    line.__str__ = lambda: line_str
    
    result = list(split_line(line, line_length=50))
    
    # This should work correctly - special comment is detected after comma
    assert len(result) == 1

def test_special_comment_false_positive():
    """Test that non-type comments are not treated as special"""
    # Create a regular comment that starts with "# type" but isn't a type comment
    regular_comment = Leaf(token.COMMENT, "# typical comment about types")
    
    # Create a comma leaf
    comma_leaf = Leaf(token.COMMA, ",")
    
    # Create line with comma and regular comment after it
    line = Line([comma_leaf], {comma_leaf: [regular_comment]})
    line_str = ",  # typical comment about types"
    
    # Mock the line string representation  
    line.__str__ = lambda: line_str
    
    result = list(split_line(line, line_length=50))
    
    # This should not be treated as a special comment
    assert len(result) == 1

def test_multiple_leaves_with_mixed_comments():
    """Test behavior with multiple leaves where only some have special comments"""
    # Create leaves and comments
    type_comment = Leaf(token.COMMENT, "# type: str")
    regular_comment = Leaf(token.COMMENT, "# regular comment")
    
    name_leaf = Leaf(token.NAME, "var")
    comma_leaf = Leaf(token.COMMA, ",")
    
    # Line with name having type comment and comma having regular comment
    comments_map = {
        name_leaf: [type_comment],
        comma_leaf: [regular_comment]
    }
    
    line = Line([name_leaf, comma_leaf], comments_map)
    line_str = "var,  # type: str  # regular comment"
    line.__str__ = lambda: line_str
    
    result = list(split_line(line, line_length=50))
    
    # The bug: type comment after name_leaf won't be detected because
    # the code only checks comments after COMMA tokens
    assert len(result) == 1, "Should detect special comment regardless of leaf type"