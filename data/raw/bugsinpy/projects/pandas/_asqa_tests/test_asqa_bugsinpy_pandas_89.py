import pytest
import pandas as pd
import numpy as np


def test_unstack_multiple_with_incompatible_fill_value():
    """Test that unstack fails when fill_value is incompatible with data type"""
    # Create a DataFrame with integer data
    df = pd.DataFrame({
        'A': [1, 2, 3, 4],
        'B': [10, 20, 30, 40],
        'C': [100, 200, 300, 400]
    })
    df = df.set_index(['A', 'B'])
    
    # Try to unstack with a string fill_value on numeric data
    # This should cause issues with type compatibility
    with pytest.raises((TypeError, ValueError)):
        df.unstack(level=0, fill_value="invalid_string")


def test_unstack_multiple_with_datetime_fill_value_on_numeric_data():
    """Test that unstack fails when datetime fill_value is used on numeric data"""
    df = pd.DataFrame({
        'A': [1, 2, 3, 4],
        'B': [10, 20, 30, 40],
        'C': [100, 200, 300, 400]
    })
    df = df.set_index(['A', 'B'])
    
    # Try to use datetime as fill_value for numeric data
    datetime_fill = pd.Timestamp('2023-01-01')
    with pytest.raises((TypeError, ValueError)):
        df.unstack(level=0, fill_value=datetime_fill)


def test_unstack_multiple_with_complex_fill_value_on_string_data():
    """Test that unstack fails when complex fill_value is used on string data"""
    df = pd.DataFrame({
        'A': ['x', 'y', 'z', 'w'],
        'B': ['a', 'b', 'c', 'd'],
        'C': ['foo', 'bar', 'baz', 'qux']
    })
    df = df.set_index(['A', 'B'])
    
    # Try to use complex number as fill_value for string data
    complex_fill = 1 + 2j
    with pytest.raises((TypeError, ValueError)):
        df.unstack(level=0, fill_value=complex_fill)


def test_unstack_multiple_preserves_original_behavior_without_fill_value():
    """Test that unstack still works correctly when fill_value is None"""
    df = pd.DataFrame({
        'A': [1, 2, 1, 2],
        'B': [10, 20, 30, 40],
        'C': [100, 200, 300, 400]
    })
    df = df.set_index(['A', 'B'])
    
    # This should work as before
    result = df.unstack(level=0, fill_value=None)
    
    # Verify the result has the expected structure
    assert isinstance(result, pd.DataFrame)
    assert result.shape[1] > df.shape[1]  # Should have more columns after unstacking


def test_unstack_multiple_with_object_fill_value_type_mismatch():
    """Test type coercion issues when fill_value doesn't match column dtypes"""
    # Create DataFrame with mixed types
    df = pd.DataFrame({
        'A': [1, 2, 3, 4],
        'B': [1.1, 2.2, 3.3, 4.4],
        'C': [True, False, True, False]
    })
    df = df.set_index(['A'])
    
    # Use a fill_value that might cause type coercion issues
    result = df.unstack(level=0, fill_value="mixed_type")
    
    # Check if the result maintains data integrity
    # This might expose issues with type handling
    assert not result.isnull().all().all(), "All values should not be null"