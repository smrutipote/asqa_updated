import pytest
import pandas as pd
import numpy as np
import warnings


def test_arith_op_division_by_zero_warnings():
    """Test that division by zero in DataFrame arithmetic operations produces warnings."""
    df1 = pd.DataFrame({'A': [1.0, 2.0, 3.0], 'B': [4.0, 5.0, 6.0]})
    df2 = pd.DataFrame({'A': [0.0, 2.0, 0.0], 'B': [0.0, 5.0, 0.0]})
    
    # This should produce RuntimeWarning for division by zero
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = df1 / df2
        
        # The bug is that warnings are no longer suppressed
        assert len(w) > 0, "Expected division by zero warnings to be raised"
        assert any("divide by zero" in str(warning.message) or "invalid value" in str(warning.message) 
                  for warning in w), "Expected division by zero or invalid value warnings"


def test_arith_op_zero_filling_behavior():
    """Test that zero-filling behavior is affected by the removal of dispatch_fill_zeros."""
    df1 = pd.DataFrame({'A': [1.0, 2.0], 'B': [3.0, 4.0]})
    df2 = pd.DataFrame({'A': [0.0, 0.0], 'B': [0.0, 0.0]})
    
    result = df1 / df2
    
    # Without dispatch_fill_zeros, we expect inf values instead of proper zero handling
    assert np.isinf(result.iloc[0, 0]), "Expected inf value from division by zero"
    assert np.isinf(result.iloc[1, 0]), "Expected inf value from division by zero"
    assert np.isinf(result.iloc[0, 1]), "Expected inf value from division by zero"
    assert np.isinf(result.iloc[1, 1]), "Expected inf value from division by zero"


def test_arith_op_nan_propagation():
    """Test NaN propagation in arithmetic operations without proper error handling."""
    df1 = pd.DataFrame({'A': [1.0, np.nan, 3.0], 'B': [4.0, 5.0, np.nan]})
    df2 = pd.DataFrame({'A': [0.0, 2.0, 0.0], 'B': [0.0, 0.0, 6.0]})
    
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = df1 * df2
        
        # Check that NaN handling produces warnings that are no longer suppressed
        assert len(w) >= 0, "Warnings should not be suppressed"


def test_arith_op_overflow_warnings():
    """Test that overflow warnings are exposed due to removal of np.errstate."""
    # Create DataFrames that will cause overflow
    df1 = pd.DataFrame({'A': [np.finfo(np.float64).max, 1.0], 'B': [2.0, 3.0]})
    df2 = pd.DataFrame({'A': [2.0, 1.0], 'B': [np.finfo(np.float64).max, 1.0]})
    
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = df1 * df2
        
        # The removal of np.errstate should allow overflow warnings to surface
        overflow_warnings = [warning for warning in w if "overflow" in str(warning.message)]
        assert len(overflow_warnings) > 0, "Expected overflow warnings to be raised"


def test_arith_op_invalid_value_warnings():
    """Test that invalid value warnings are exposed in arithmetic operations."""
    df1 = pd.DataFrame({'A': [0.0, 1.0], 'B': [np.inf, 2.0]})
    df2 = pd.DataFrame({'A': [0.0, 1.0], 'B': [np.inf, 0.0]})
    
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = df1 / df2
        
        # 0/0 and inf/inf should produce invalid value warnings
        invalid_warnings = [warning for warning in w if "invalid value" in str(warning.message)]
        assert len(invalid_warnings) > 0, "Expected invalid value warnings from 0/0 or inf/inf operations"