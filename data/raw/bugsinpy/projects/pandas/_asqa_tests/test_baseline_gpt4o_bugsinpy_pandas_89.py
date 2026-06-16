import pandas as pd
import numpy as np
import pytest

from pandas.core.reshape.reshape import _unstack_multiple

def test_unstack_multiple_with_fill_value():
    # Create a MultiIndex DataFrame with missing values after unstack
    arrays = [
        ['bar', 'bar', 'baz', 'baz', 'foo', 'foo', 'qux', 'qux'],
        ['one', 'two', 'one', 'two', 'one', 'two', 'one', 'two'],
        ['a', 'b', 'a', 'b', 'a', 'b', 'a', 'b']
    ]
    index = pd.MultiIndex.from_tuples(list(zip(*arrays)))
    data = pd.Series(np.arange(8), index=index)

    # clocs indicates the levels to unstack
    clocs = [2, 1]

    # Without fill_value, unstack will produce NaNs where data is missing
    result_without_fill = _unstack_multiple(data, clocs, fill_value=None)
    assert result_without_fill.isnull().values.any(), "Expected NaNs without fill_value"

    # With fill_value, missing values should be filled
    fill_val = 0
    result_with_fill = _unstack_multiple(data, clocs, fill_value=fill_val)
    assert not result_with_fill.isnull().values.any(), "No NaNs expected with fill_value"
    assert (result_with_fill.values == fill_val).sum() > 0, "Expected some values to be filled with fill_value"

    # Check that the filled values are exactly fill_val
    mask = result_with_fill.isnull()
    assert not mask.any(), "No nulls should remain"

if __name__ == '__main__':
    pytest.main([__file__])