import pytest
import numpy as np
from pandas import Period, PeriodIndex
from pandas.core.arrays import PeriodArray
import pandas as pd


def test_period_array_comparison_with_integer():
    """Test that PeriodArray comparison with integers still works after the change."""
    # Create a PeriodArray with monthly frequency
    periods = PeriodArray._from_sequence(['2020-01', '2020-02', '2020-03'], freq='M')
    
    # Get the actual ordinal value for comparison
    period_obj = Period('2020-01', freq='M')
    ordinal_val = period_obj.ordinal
    
    # Test comparison with integer - this should expose the bug
    result = periods == ordinal_val
    
    # This assertion will fail if integer comparison is broken
    assert isinstance(result, np.ndarray)
    assert result.dtype == bool
    assert result[0] == True


def test_period_array_less_than_integer():
    """Test less than comparison between PeriodArray and integer."""
    periods = PeriodArray._from_sequence(['2020-01', '2020-02', '2020-03'], freq='M')
    
    # Get ordinal for 2020-02
    period_obj = Period('2020-02', freq='M')
    ordinal_val = period_obj.ordinal
    
    # Test less than comparison with integer
    result = periods < ordinal_val
    
    # Should return boolean array with first element True
    assert isinstance(result, np.ndarray)
    assert result[0] == True
    assert result[1] == False


def test_period_array_greater_than_integer():
    """Test greater than comparison between PeriodArray and integer."""
    periods = PeriodArray._from_sequence(['2020-01', '2020-02', '2020-03'], freq='M')
    
    # Get ordinal for 2020-01
    period_obj = Period('2020-01', freq='M')
    ordinal_val = period_obj.ordinal
    
    # Test greater than comparison with integer
    result = periods > ordinal_val
    
    # Should return boolean array with last two elements True
    assert isinstance(result, np.ndarray)
    assert result[0] == False
    assert result[1] == True
    assert result[2] == True


def test_period_index_comparison_with_integer():
    """Test that PeriodIndex comparison with integers works."""
    pi = PeriodIndex(['2020-01', '2020-02', '2020-03'], freq='M')
    
    # Get ordinal for comparison
    period_obj = Period('2020-01', freq='M')
    ordinal_val = period_obj.ordinal
    
    # This uses the underlying PeriodArray comparison
    result = pi == ordinal_val
    
    assert isinstance(result, np.ndarray)
    assert result.dtype == bool
    assert result[0] == True


def test_period_array_integer_comparison_edge_cases():
    """Test edge cases for integer comparison with PeriodArray."""
    periods = PeriodArray._from_sequence(['2020-01', '2020-02'], freq='M')
    
    # Test with negative integer
    result = periods > -1
    assert all(result)
    
    # Test with very large integer
    result = periods < 999999999
    assert all(result)