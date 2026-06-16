import pandas as pd
import numpy as np
import pytest

def test_unstack_multiple_fill_value():
    """Test that _unstack_multiple properly handles fill_value parameter."""
    # Create a MultiIndex DataFrame with missing values
    arrays = [['A', 'A', 'B', 'B'], ['one', 'two', 'one', 'two']]
    index = pd.MultiIndex.from_arrays(arrays, names=['first', 'second'])
    df = pd.DataFrame({'values': [1, np.nan, 3, 4]}, index=index)
    
    # Add another level to create a scenario where unstack_multiple would be used
    df = df.stack()
    df.index.names = ['first', 'second', 'third']
    
    # Test with fill_value specified
    from pandas.core.reshape.reshape import _unstack_multiple
    
    # This should use the fill_value parameter
    result_with_fill = _unstack_multiple(df, [1, 2], fill_value=-999)
    
    # Test without fill_value (should use NaN)
    result_without_fill = _unstack_multiple(df, [1, 2], fill_value=None)
    
    # The results should be different when fill_value is specified
    # With fill_value, missing values should be -999
    # Without fill_value, missing values should be NaN
    
    # Check that fill_value is actually used
    assert not result_with_fill.equals(result_without_fill), "Fill value should make a difference"
    
    # More specific test with a clearer example
    # Create a DataFrame that will definitely have missing values after unstacking
    idx = pd.MultiIndex.from_product([['A', 'B'], ['X', 'Y'], ['1', '2']], 
                                     names=['level0', 'level1', 'level2'])
    df2 = pd.DataFrame({'value': range(8)}, index=idx)
    
    # Remove some rows to create missing combinations
    df2 = df2.drop([('A', 'X', '2'), ('B', 'Y', '1')])
    
    # Test unstacking with fill_value
    result_filled = _unstack_multiple(df2, [1, 2], fill_value=-999)
    result_default = _unstack_multiple(df2, [1, 2], fill_value=None)
    
    # Check that -999 appears in the filled result where NaN appears in default
    filled_values = result_filled.values
    default_values = result_default.values
    
    # Where default has NaN, filled should have -999
    nan_mask = pd.isna(default_values)
    if nan_mask.any():
        assert (filled_values[nan_mask] == -999).all(), "Fill value not properly applied"

def test_unstack_multiple_preserves_fill_value_behavior():
    """Test that the behavior matches pandas unstack with fill_value."""
    # Create test data
    idx = pd.MultiIndex.from_product([['A', 'B'], ['X', 'Y']], names=['l0', 'l1'])
    df = pd.DataFrame({'val': [1, 2, 3, 4]}, index=idx)
    
    # Compare single unstack with fill_value vs _unstack_multiple
    from pandas.core.reshape.reshape import _unstack_multiple
    
    single_unstack = df.unstack('l1', fill_value=-999)
    multiple_unstack = _unstack_multiple(df, [1], fill_value=-999)
    
    pd.testing.assert_frame_equal(single_unstack, multiple_unstack)

if __name__ == "__main__":
    test_unstack_multiple_fill_value()
    test_unstack_multiple_preserves_fill_value_behavior()
    print("All tests passed!")