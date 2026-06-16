import token
import pytest

from black import split_line, is_special_comment
from black import Line, Leaf, STANDALONE_COMMENT


class DummyLeaf:
    def __init__(self, type_, value):
        self.type = type_
        self.value = value

    def __hash__(self):
        return hash((self.type, self.value))

    def __eq__(self, other):
        if not isinstance(other, DummyLeaf):
            return False
        return self.type == other.type and self.value == other.value


class DummyLine:
    def __init__(self, leaves, comments_map, should_explode=False):
        self.leaves = leaves
        self._comments_map = comments_map
        self.should_explode = should_explode

    def comments_after(self, leaf):
        # Return comments associated with the leaf
        return self._comments_map.get(leaf, [])

    def __str__(self):
        # Compose line string from leaves and comments for is_line_short_enough
        parts = []
        for leaf in self.leaves:
            parts.append(leaf.value)
            for comment in self.comments_after(leaf):
                parts.append(comment.value)
        return "".join(parts) + "\n"


def make_comment(value):
    return DummyLeaf(token.COMMENT, value)


def make_comma():
    return DummyLeaf(token.COMMA, ",")


def make_other(value):
    return DummyLeaf(token.NAME, value)


def test_is_special_comment_detects_type_comment():
    comment = make_comment("# type: ignore")
    assert is_special_comment(comment) is True

    comment = make_comment("# type: something else")
    assert is_special_comment(comment) is True

    comment = make_comment("# not a type comment")
    assert is_special_comment(comment) is False

    # STANDALONE_COMMENT type with type comment value
    standalone = DummyLeaf(STANDALONE_COMMENT, "# type: ignore")
    assert is_special_comment(standalone) is True

    # Non-comment leaf
    leaf = make_other("foo")
    assert is_special_comment(leaf) is False


def test_split_line_skips_splitting_with_special_comment_after_comma():
    # Setup leaves: NAME, COMMA, NAME
    leaf1 = make_other("a")
    comma = make_comma()
    leaf2 = make_other("b")

    # Attach a special comment after the comma
    special_comment = make_comment("# type: ignore")

    # Map comments after leaves
    comments_map = {
        leaf1: [],
        comma: [special_comment],
        leaf2: [],
    }

    line = DummyLine([leaf1, comma, leaf2], comments_map, should_explode=False)

    # We patch is_line_short_enough to always return False to force split_line to try splitting
    # but since special comment is present after comma, split_line should yield the original line (no split)
    def fake_is_line_short_enough(line, line_length, line_str):
        return False

    # Patch is_line_short_enough in black module
    import black

    original_is_line_short_enough = black.is_line_short_enough
    black.is_line_short_enough = fake_is_line_short_enough

    try:
        result = list(split_line(line, line_length=80))
        # Because of special comment after comma, split_line should yield the original line (no splitting)
        assert len(result) == 1
        assert result[0] is line
    finally:
        black.is_line_short_enough = original_is_line_short_enough


def test_split_line_splits_when_no_special_comment():
    leaf1 = make_other("a")
    comma = make_comma()
    leaf2 = make_other("b")

    comments_map = {
        leaf1: [],
        comma: [],
        leaf2: [],
    }

    line = DummyLine([leaf1, comma, leaf2], comments_map, should_explode=False)

    # Patch is_line_short_enough to False to force splitting
    import black

    original_is_line_short_enough = black.is_line_short_enough
    black.is_line_short_enough = lambda line, line_length, line_str: False

    try:
        result = list(split_line(line, line_length=80))
        # Because no special comment, split_line should attempt to split and yield multiple lines
        # The exact output depends on black's internal logic, but it should not yield the original line as is
        assert len(result) > 1
        # None of the yielded lines should be the original line object
        assert all(r is not line for r in result)
    finally:
        black.is_line_short_enough = original_is_line_short_enough


def test_split_line_yields_line_if_short_enough_and_no_special_comment():
    leaf1 = make_other("a")
    comma = make_comma()
    leaf2 = make_other("b")

    comments_map = {
        leaf1: [],
        comma: [],
        leaf2: [],
    }

    line = DummyLine([leaf1, comma, leaf2], comments_map, should_explode=False)

    # Patch is_line_short_enough to True to simulate short line
    import black

    original_is_line_short_enough = black.is_line_short_enough
    black.is_line_short_enough = lambda line, line_length, line_str: True

    try:
        result = list(split_line(line, line_length=80))
        # Should yield the original line as is
        assert len(result) == 1
        assert result[0] is line
    finally:
        black.is_line_short_enough = original_is_line_short_enough