import pandas as pd
import numpy as np
import pytest

from pandas.core.reshape.reshape import _unstack_multiple

def test_unstack_multiple_with_fill_value():
    # Create a MultiIndex DataFrame with missing values after unstack
    arrays = [
        ['bar', 'bar', 'baz', 'baz', 'foo', 'foo', 'qux', 'qux'],
        ['one', 'two', 'one', 'two', 'one', 'two', 'one', 'two'],
        ['A', 'B', 'A', 'B', 'A', 'B', 'A', 'B']
    ]
    index = pd.MultiIndex.from_tuples(list(zip(*arrays)))
    data = pd.Series(np.arange(8), index=index)

    # clocs to unstack multiple levels
    clocs = [1, 2]

    # Use fill_value to fill missing values after unstack
    # The original code intended to pass fill_value to unstack
    # but the diff removed it, causing missing values to remain NaN
    result = _unstack_multiple(data, clocs, fill_value=0)

    # Check that no NaN values remain after unstack with fill_value
    assert not result.isnull().values.any(), "NaN values found despite fill_value=0"

    # Check that the fill_value is correctly applied
    assert (result.values == 0).sum() > 0, "fill_value=0 not applied correctly"

if __name__ == '__main__':
    pytest.main([__file__])
