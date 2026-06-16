import numpy as np
import pandas as pd
import warnings


def test_arith_op_division_by_zero_warning_suppression():
    """Test that division by zero warnings are improperly suppressed in DataFrame arithmetic operations."""
    # Create DataFrames with zeros that will cause division by zero
    df1 = pd.DataFrame({'A': [1.0, 2.0, 3.0], 'B': [4.0, 5.0, 6.0]})
    df2 = pd.DataFrame({'A': [1.0, 0.0, 3.0], 'B': [0.0, 5.0, 6.0]})
    
    # This should generate numpy warnings for division by zero, but they're being suppressed
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = df1 / df2
        
        # The bug is that warnings are suppressed - we should have gotten warnings
        # but the errstate(all="ignore") prevents them
        division_warnings = [warning for warning in w if "divide by zero" in str(warning.message).lower() or "invalid value" in str(warning.message).lower()]
        
        # This assertion will fail because warnings are being suppressed when they shouldn't be
        assert len(division_warnings) > 0, "Division by zero warnings should not be suppressed in DataFrame arithmetic operations"


def test_arith_op_invalid_operation_warning_suppression():
    """Test that invalid operation warnings are improperly suppressed."""
    # Create DataFrames that will cause invalid operations (0/0, inf-inf, etc.)
    df1 = pd.DataFrame({'A': [0.0, np.inf, 1.0], 'B': [np.inf, 1.0, 2.0]})
    df2 = pd.DataFrame({'A': [0.0, np.inf, 0.0], 'B': [np.inf, 0.0, 0.0]})
    
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = df1 - df2  # This should produce inf - inf = nan warnings
        
        invalid_warnings = [warning for warning in w if "invalid value" in str(warning.message).lower()]
        
        # This should fail because the errstate is suppressing legitimate warnings
        assert len(invalid_warnings) > 0, "Invalid operation warnings should not be suppressed"


def test_dispatch_fill_zeros_modifies_legitimate_results():
    """Test that dispatch_fill_zeros incorrectly modifies legitimate arithmetic results."""
    # Create a case where the result should contain actual zeros from valid arithmetic
    df1 = pd.DataFrame({'A': [2.0, 4.0, 6.0], 'B': [1.0, 3.0, 5.0]})
    df2 = pd.DataFrame({'A': [2.0, 2.0, 3.0], 'B': [1.0, 3.0, 5.0]})
    
    # Subtraction that should legitimately result in zeros
    result = df1 - df2
    expected = pd.DataFrame({'A': [0.0, 2.0, 3.0], 'B': [0.0, 0.0, 0.0]})
    
    # If dispatch_fill_zeros is incorrectly modifying legitimate zero results,
    # this assertion will fail
    pd.testing.assert_frame_equal(result, expected, check_exact=True)


def test_arith_op_overflow_warning_suppression():
    """Test that overflow warnings are improperly suppressed."""
    # Create DataFrames with very large numbers that will cause overflow
    large_val = np.finfo(np.float64).max / 2
    df1 = pd.DataFrame({'A': [large_val, 1.0], 'B': [large_val, 2.0]})
    df2 = pd.DataFrame({'A': [large_val, 1.0], 'B': [large_val, 2.0]})
    
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = df1 * df2  # This should cause overflow warnings
        
        overflow_warnings = [warning for warning in w if "overflow" in str(warning.message).lower()]
        
        # This assertion should fail because overflow warnings are being suppressed
        assert len(overflow_warnings) > 0, "Overflow warnings should not be suppressed in DataFrame arithmetic operations"


def test_dispatch_fill_zeros_changes_nan_behavior():
    """Test that dispatch_fill_zeros incorrectly handles NaN values in arithmetic results."""
    # Create DataFrames where arithmetic should produce NaN
    df1 = pd.DataFrame({'A': [np.nan, 1.0, 2.0], 'B': [1.0, np.nan, 3.0]})
    df2 = pd.DataFrame({'A': [1.0, 2.0, 3.0], 'B': [2.0, 3.0, 4.0]})
    
    result = df1 + df2
    
    # Check if NaN values are preserved correctly
    # If dispatch_fill_zeros is incorrectly modifying NaN results, this will fail
    assert pd.isna(result.loc[0, 'A']), "NaN in arithmetic result should be preserved"
    assert pd.isna(result.loc[1, 'B']), "NaN in arithmetic result should be preserved"
    assert result.loc[1, 'A'] == 3.0, "Valid arithmetic result should not be modified"
    assert result.loc[2, 'B'] == 7.0, "Valid arithmetic result should not be modified"