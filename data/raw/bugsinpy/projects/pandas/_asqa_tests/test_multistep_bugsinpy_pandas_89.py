import pytest
import pandas as pd
from pandas.core.reshape.reshape import _unstack_multiple

def test_unstack_multiple_with_fill_value():
    # Create a MultiIndex Series with missing values after unstack
    index = pd.MultiIndex.from_tuples(
        [('a', 1), ('a', 2), ('b', 1)],
        names=['first', 'second']
    )
    data = pd.Series([10, 20, 30], index=index)

    # clocs corresponds to the levels to unstack
    clocs = [1, 0]  # unstack second level first, then first level

    # Call _unstack_multiple with fill_value=None (default)
    result_none = _unstack_multiple(data, clocs, fill_value=None)

    # Call _unstack_multiple with fill_value=0
    result_zero = _unstack_multiple(data, clocs, fill_value=0)

    # When fill_value=None, missing values should be NaN
    assert result_none.isna().values.any(), "Expected NaNs when fill_value=None"

    # When fill_value=0, missing values should be filled with 0
    assert not result_zero.isna().values.any(), "Expected no NaNs when fill_value=0"
    assert (result_zero.values == 0).sum() > 0, "Expected some values filled with 0"

    # The shape of the result should be the same regardless of fill_value
    assert result_none.shape == result_zero.shape

    # The values that exist in the original data should be equal in both results
    mask = ~result_none.isna()
    assert (result_none[mask] == result_zero[mask]).all().all()

def test_unstack_multiple_fill_value_changes_behavior():
    # Setup data that will produce missing values after unstack
    index = pd.MultiIndex.from_tuples(
        [('x', 'a'), ('x', 'b'), ('y', 'a')],
        names=['level_0', 'level_1']
    )
    s = pd.Series([1, 2, 3], index=index)

    # Unstack level_1 then level_0
    clocs = [1, 0]

    # Without fill_value, missing values are NaN
    result_default = _unstack_multiple(s, clocs)
    assert result_default.isna().values.any()

    # With fill_value=99, missing values are filled with 99
    result_filled = _unstack_multiple(s, clocs, fill_value=99)
    assert not result_filled.isna().values.any()
    assert (result_filled == 99).values.any()

    # Check that the fill_value is actually applied only to missing entries
    # The index and columns of result_filled are MultiIndex or Index objects
    # We need to check which positions correspond to original data
    # The original data index is MultiIndex with two levels: level_0 and level_1
    # After unstacking level_1 then level_0, the result is a DataFrame with index from level_0 and columns from level_1

    for idx in result_filled.index:
        for col in result_filled.columns:
            if (idx, col) not in s.index:
                assert result_filled.loc[idx, col] == 99
            else:
                # Values from original data should be unchanged
                assert result_filled.loc[idx, col] == s.loc[(idx, col)]

if __name__ == "__main__":
    pytest.main([__file__])