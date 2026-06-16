import pytest
import pandas as pd
import numpy as np
from pandas import DataFrame, Series


def test_frame_apply_empty_agg_axis_reduction():
    """Test FrameApply._apply_standard with empty aggregation axis and reduction."""
    # Create a DataFrame with no columns (empty agg_axis)
    df = DataFrame(index=[0, 1, 2])
    
    # Define a function that should return a scalar when applied
    def sum_func(x):
        return x.sum()
    
    # Apply the function - this should trigger the bug
    # The old code would return Series([np.nan], index=[])
    # The new code tries to call f(Series([])) and use that result
    result = df.apply(sum_func, axis=1)
    
    # With empty columns, sum_func(Series([])) returns 0, not np.nan
    # So the result should be Series([0, 0, 0]) not Series([np.nan, np.nan, np.nan])
    expected = Series([0, 0, 0], index=[0, 1, 2])
    
    pd.testing.assert_series_equal(result, expected)


def test_frame_apply_empty_agg_axis_no_reduction():
    """Test FrameApply._apply_standard with empty agg_axis when function returns Series."""
    # Create DataFrame with no columns
    df = DataFrame(index=[0, 1, 2])
    
    # Function that returns a Series (should not reduce)
    def identity_func(x):
        return x
    
    result = df.apply(identity_func, axis=1)
    expected = df.copy()
    
    pd.testing.assert_frame_equal(result, expected)


def test_frame_apply_non_empty_agg_axis_reduction():
    """Test FrameApply._apply_standard with non-empty agg_axis and reduction."""
    df = DataFrame({'A': [1, 2, 3], 'B': [4, 5, 6]})
    
    def sum_func(x):
        return x.sum()
    
    result = df.apply(sum_func, axis=1)
    expected = Series([5, 7, 9], index=[0, 1, 2])
    
    pd.testing.assert_series_equal(result, expected)


def test_frame_apply_function_exception_handling():
    """Test that function exceptions are properly handled in empty case."""
    df = DataFrame(index=[0, 1])
    
    def failing_func(x):
        if len(x) == 0:
            raise ValueError("Cannot process empty series")
        return x.sum()
    
    # This should not raise an exception due to the try/except block
    result = df.apply(failing_func, axis=1)
    expected = df.copy()
    
    pd.testing.assert_frame_equal(result, expected)


def test_frame_apply_empty_dataframe_completely():
    """Test with completely empty DataFrame (no rows, no columns)."""
    df = DataFrame()
    
    def sum_func(x):
        return x.sum()
    
    result = df.apply(sum_func, axis=1)
    expected = Series([], dtype=float)
    
    pd.testing.assert_series_equal(result, expected)