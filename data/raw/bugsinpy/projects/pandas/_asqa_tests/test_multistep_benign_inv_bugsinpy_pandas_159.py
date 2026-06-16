import numpy as np
import pandas as pd
import pytest

def test_arith_op_zero_division_warning():
    # Create DataFrames with zeros to trigger potential division warnings
    df1 = pd.DataFrame({"A": [1, 0, 3], "B": [4, 5, 0]})
    df2 = pd.DataFrame({"A": [0, 0, 0], "B": [0, 0, 0]})

    # Now, warnings may be raised. We test that a warning is indeed raised.
    with pytest.warns(RuntimeWarning):
        result = df1 / df2

    # Check that the result contains inf or nan where division by zero occurred
    assert np.isinf(result.loc[0, "A"]) or np.isnan(result.loc[0, "A"])
    assert np.isinf(result.loc[1, "A"]) or np.isnan(result.loc[1, "A"])
    assert np.isinf(result.loc[2, "B"]) or np.isnan(result.loc[2, "B"])

def test_arith_op_zero_fill_behavior():
    # Create DataFrames with zeros and test addition
    df1 = pd.DataFrame({"A": [0, 2, 0], "B": [3, 0, 4]})
    df2 = pd.DataFrame({"A": [1, 0, 3], "B": [0, 5, 0]})

    # Result should be straightforward addition without zero-filling adjustments
    result = df1 + df2

    expected = pd.DataFrame({"A": [1, 2, 3], "B": [3, 5, 4]})
    pd.testing.assert_frame_equal(result, expected)

def test_arith_op_no_errstate_warning_on_valid_ops():
    # Create DataFrames with no zero division to confirm no warnings raised
    df1 = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]})
    df2 = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]})

    # No warnings expected here
    with pytest.warns(None) as record:
        result = df1 * df2

    assert len(record) == 0
    expected = pd.DataFrame({"A": [1, 4, 9], "B": [16, 25, 36]})
    pd.testing.assert_frame_equal(result, expected)