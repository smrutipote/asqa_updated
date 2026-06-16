import tokenize
import io
import black
from black import Line, Leaf, token, STANDALONE_COMMENT

# Helper to create a Leaf
class DummyLeaf:
    def __init__(self, type_, value):
        self.type = type_
        self.value = value

# Helper to create a Line with leaves and comments
class DummyLine:
    def __init__(self, leaves, comments_map, should_explode=False):
        self.leaves = leaves
        self._comments_map = comments_map
        self.should_explode = should_explode

    def comments_after(self, leaf):
        return self._comments_map.get(leaf, [])

    def __str__(self):
        # Just join leaf values
        return ''.join(leaf.value for leaf in self.leaves)


def test_split_line_with_special_comment():
    # Create leaves: a comma leaf and a name leaf
    comma_leaf = DummyLeaf(token.COMMA, ',')
    name_leaf = DummyLeaf(token.NAME, 'x')

    # Create a special comment leaf
    special_comment_leaf = DummyLeaf(token.COMMENT, '# type: ignore')

    # Map comments after comma leaf to include the special comment
    comments_map = {
        comma_leaf: [special_comment_leaf],
        name_leaf: []
    }

    # Create a line with these leaves and comments
    line = DummyLine(leaves=[name_leaf, comma_leaf], comments_map=comments_map, should_explode=False)

    # Patch is_line_short_enough to always return True for testing
    def fake_is_line_short_enough(line_arg, line_length, line_str):
        return True

    # Patch black.is_line_short_enough
    original_is_line_short_enough = black.is_line_short_enough
    black.is_line_short_enough = fake_is_line_short_enough

    # Call split_line and collect results
    results = list(black.split_line(line, line_length=80))

    # Restore original function
    black.is_line_short_enough = original_is_line_short_enough

    # Because of special comment, split_line should NOT yield the line as is
    # It should proceed to splitting (yielding nothing here means no early return)
    assert results == [], "split_line should not yield line when special comment present"


def test_split_line_without_special_comment():
    # Create leaves: a comma leaf and a name leaf
    comma_leaf = DummyLeaf(token.COMMA, ',')
    name_leaf = DummyLeaf(token.NAME, 'x')

    # No comments after leaves
    comments_map = {
        comma_leaf: [],
        name_leaf: []
    }

    # Create a line with these leaves and comments
    line = DummyLine(leaves=[name_leaf, comma_leaf], comments_map=comments_map, should_explode=False)

    # Patch is_line_short_enough to always return True for testing
    def fake_is_line_short_enough(line_arg, line_length, line_str):
        return True

    # Patch black.is_line_short_enough
    original_is_line_short_enough = black.is_line_short_enough
    black.is_line_short_enough = fake_is_line_short_enough

    # Call split_line and collect results
    results = list(black.split_line(line, line_length=80))

    # Restore original function
    black.is_line_short_enough = original_is_line_short_enough

    # Because no special comment, split_line should yield the line as is
    assert results == [line], "split_line should yield line when no special comment present"


if __name__ == '__main__':
    test_split_line_with_special_comment()
    test_split_line_without_special_comment()
    print("All tests passed.")
