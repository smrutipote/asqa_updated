import pytest
import pandas as pd
import numpy as np
from pandas.core.reshape.reshape import _unstack_multiple

def test_unstack_multiple_with_fill_value():
    # Create a MultiIndex DataFrame with missing values after unstacking
    index = pd.MultiIndex.from_tuples(
        [('a', 1), ('a', 2), ('b', 1)],
        names=['first', 'second']
    )
    data = pd.Series([10, 20, 30], index=index)

    # clocs corresponds to the levels to unstack
    clocs = [1]  # unstack the 'second' level

    # Use fill_value to fill missing entries after unstacking
    fill_value = 0

    # Expected DataFrame with NaN for missing values (fill_value is ignored)
    expected = pd.DataFrame({
        1: [10, 30],
        2: [20, np.nan]
    }, index=['a', 'b'])

    # Call _unstack_multiple with fill_value (which is ignored)
    result = _unstack_multiple(data, clocs, fill_value=fill_value)

    # Check that missing values remain NaN (fill_value is ignored)
    pd.testing.assert_frame_equal(result, expected)

def test_unstack_multiple_without_fill_value():
    # Similar test but without fill_value, should behave normally
    index = pd.MultiIndex.from_tuples(
        [('a', 1), ('a', 2), ('b', 1)],
        names=['first', 'second']
    )
    data = pd.Series([10, 20, 30], index=index)
    clocs = [1]

    # Expected DataFrame with NaN for missing values
    expected = pd.DataFrame({
        1: [10, 30],
        2: [20, np.nan]
    }, index=['a', 'b'])

    result = _unstack_multiple(data, clocs)

    pd.testing.assert_frame_equal(result, expected)

if __name__ == "__main__":
    pytest.main([__file__])