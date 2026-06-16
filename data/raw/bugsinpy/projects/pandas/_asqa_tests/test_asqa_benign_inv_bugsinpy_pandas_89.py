import pytest
import pandas as pd
import numpy as np


def test_unstack_multiple_fill_value_handling():
    """Test that unstack properly handles fill_value parameter for missing data."""
    # Create a MultiIndex DataFrame with missing values that will need filling
    arrays = [['A', 'A', 'B', 'B'], ['one', 'two', 'one', 'two']]
    index = pd.MultiIndex.from_arrays(arrays, names=['first', 'second'])
    df = pd.DataFrame({'values': [1, np.nan, 3, 4]}, index=index)
    
    # Add another level to make it truly multi-level unstacking
    df = df.stack()
    df.index.names = ['first', 'second', 'third']
    
    # Test with fill_value specified
    result_with_fill = df.unstack([1], fill_value=-999)
    
    # Test without fill_value (current buggy behavior)
    result_without_fill = df.unstack([1])
    
    # The results should be different when fill_value is specified vs None
    # With fill_value=-999, missing values should be filled with -999
    # Without fill_value, missing values should remain as NaN
    assert not result_with_fill.equals(result_without_fill), "Results should differ when fill_value is specified"
    
    # Check that fill_value is actually used when specified
    has_fill_value = (result_with_fill == -999).any().any()
    assert has_fill_value, "fill_value should be present in result when specified"


def test_unstack_multiple_preserves_fill_value_behavior():
    """Test that unstack respects the fill_value parameter across multiple unstacking operations."""
    # Create a more complex MultiIndex with guaranteed missing values after unstacking
    idx = pd.MultiIndex.from_product([['A', 'B'], ['X', 'Y'], ['1', '2']], 
                                   names=['level0', 'level1', 'level2'])
    # Create sparse data that will have missing values when unstacked
    data = pd.Series([1, np.nan, 3, np.nan, 5, np.nan, 7, 8], index=idx)
    
    # Remove some entries to create structural missing values
    data = data.drop([('A', 'Y', '1'), ('B', 'X', '2')])
    
    # Test unstacking multiple levels with fill_value
    result = data.unstack([1, 2], fill_value=42)
    
    # Check that the fill_value appears in the result
    assert (result == 42).any().any(), "fill_value=42 should appear in unstacked result"
    
    # Test that NaN values are replaced with fill_value
    assert not result.isna().any().any(), "No NaN values should remain when fill_value is specified"


def test_unstack_multiple_different_fill_values():
    """Test that different fill_values produce different results."""
    # Create test data with missing values
    idx = pd.MultiIndex.from_product([['A', 'B'], ['X', 'Y']], names=['lev0', 'lev1'])
    data = pd.Series([1, np.nan, np.nan, 4], index=idx)
    
    # Test with different fill values
    result1 = data.unstack([1], fill_value=0)
    result2 = data.unstack([1], fill_value=999)
    
    # Results should be different
    assert not result1.equals(result2), "Different fill_values should produce different results"
    
    # Check specific fill values are present
    assert (result1 == 0).any().any(), "fill_value=0 should be present in first result"
    assert (result2 == 999).any().any(), "fill_value=999 should be present in second result"