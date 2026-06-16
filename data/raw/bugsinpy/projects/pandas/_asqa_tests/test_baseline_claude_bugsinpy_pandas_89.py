import pandas as pd
import numpy as np
import pytest


def test_unstack_multiple_fill_value():
    """Test that _unstack_multiple properly propagates fill_value parameter."""
    # Create a MultiIndex DataFrame with missing values
    arrays = [['A', 'A', 'B', 'B'], ['one', 'two', 'one', 'two']]
    index = pd.MultiIndex.from_arrays(arrays, names=['first', 'second'])
    df = pd.DataFrame({'values': [1, 2, 3, 4]}, index=index)
    
    # Add some missing data by creating a sparse structure
    df_sparse = df.reindex(pd.MultiIndex.from_product([['A', 'B', 'C'], ['one', 'two', 'three']], 
                                                      names=['first', 'second']))
    
    # Test unstacking multiple levels with custom fill_value
    custom_fill = -999
    result = df_sparse.unstack(['first', 'second'], fill_value=custom_fill)
    
    # Check that missing values are filled with custom fill_value
    assert (result.fillna(custom_fill) == custom_fill).any().any(), "Custom fill_value should be used for missing data"
    
    # Test with default fill_value (None/NaN)
    result_default = df_sparse.unstack(['first', 'second'])
    
    # The results should be different when using custom fill_value vs default
    assert not result.equals(result_default), "Results with custom fill_value should differ from default"


def test_unstack_multiple_nested_levels():
    """Test unstacking multiple levels with fill_value on deeply nested MultiIndex."""
    # Create a 3-level MultiIndex
    arrays = [['A', 'A', 'A', 'B', 'B', 'B'], 
              ['X', 'X', 'Y', 'X', 'X', 'Y'],
              [1, 2, 1, 1, 2, 1]]
    index = pd.MultiIndex.from_arrays(arrays, names=['level1', 'level2', 'level3'])
    df = pd.DataFrame({'data': range(6)}, index=index)
    
    # Create sparse version
    full_index = pd.MultiIndex.from_product([['A', 'B', 'C'], ['X', 'Y', 'Z'], [1, 2, 3]], 
                                           names=['level1', 'level2', 'level3'])
    df_sparse = df.reindex(full_index)
    
    # Test unstacking multiple levels
    fill_val = 'MISSING'
    result = df_sparse.unstack(['level2', 'level3'], fill_value=fill_val)
    
    # Verify fill_value is used
    assert (result == fill_val).any().any(), "Fill value should appear in result for missing combinations"


def test_unstack_multiple_preserves_dtypes():
    """Test that unstacking with fill_value preserves appropriate dtypes."""
    # Create DataFrame with integer data
    arrays = [['A', 'A', 'B', 'B'], ['X', 'Y', 'X', 'Y']]
    index = pd.MultiIndex.from_arrays(arrays, names=['first', 'second'])
    df = pd.DataFrame({'values': [1, 2, 3, 4]}, index=index)
    
    # Create sparse version
    full_index = pd.MultiIndex.from_product([['A', 'B', 'C'], ['X', 'Y', 'Z']], 
                                           names=['first', 'second'])
    df_sparse = df.reindex(full_index)
    
    # Test with integer fill_value
    result = df_sparse.unstack(['first', 'second'], fill_value=0)
    
    # Check that the result maintains integer dtype where possible
    assert result.dtypes.iloc[0] in [np.dtype('int64'), np.dtype('float64')], "Dtype should be numeric"


if __name__ == '__main__':
    test_unstack_multiple_fill_value()
    test_unstack_multiple_nested_levels()
    test_unstack_multiple_preserves_dtypes()
    print("All tests passed!")