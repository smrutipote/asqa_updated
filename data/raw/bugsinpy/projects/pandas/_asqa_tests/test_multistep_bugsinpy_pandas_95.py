import pytest
import numpy as np
import pandas as pd
from pandas import Period, PeriodArray

def test_period_array_comparison_with_int():
    # Create a PeriodArray with monthly frequency
    periods = pd.period_range("2020-01", periods=3, freq="M")
    arr = PeriodArray(periods)

    # Test equality comparison with int
    result_eq = arr == 2020
    assert isinstance(result_eq, np.ndarray)
    # Since 2020 is not a Period, comparison should be elementwise False
    assert np.all(result_eq == False)

    # Test less than comparison with int
    result_lt = arr < 2020
    assert isinstance(result_lt, np.ndarray)
    # Since 2020 is int, comparison should be elementwise False
    assert np.all(result_lt == False)

    # Test that comparing with int does not raise TypeError or ValueError
    try:
        _ = arr == 2020
        _ = arr < 2020
    except Exception as e:
        pytest.fail(f"Comparison with int raised an unexpected exception: {e}")

def test_period_array_comparison_with_period_and_int():
    # Create PeriodArray
    periods = pd.period_range("2020-01", periods=3, freq="M")
    arr = PeriodArray(periods)

    # Compare with a Period scalar - should work as expected
    p = Period("2020-02", freq="M")
    result = arr == p
    expected = np.array([False, True, False])
    assert np.array_equal(result, expected)

    # Compare with int - should not convert int to Period, so comparison should be False
    result_int = arr == 2020
    assert np.all(result_int == False)

def test_period_array_comparison_with_invalid_string():
    periods = pd.period_range("2020-01", periods=3, freq="M")
    arr = PeriodArray(periods)

    # Compare with a string that cannot be parsed as Period
    result = arr == "not_a_period"
    # Should return array of False without error
    assert np.all(result == False)

def test_period_array_comparison_with_nat():
    periods = pd.period_range("2020-01", periods=3, freq="M")
    arr = PeriodArray(periods)

    # Compare with NaT
    result = arr == pd.NaT
    # Should return array of False
    assert np.all(result == False)

def test_period_array_comparison_with_recognized_scalar():
    periods = pd.period_range("2020-01", periods=3, freq="M")
    arr = PeriodArray(periods)

    # Compare with recognized scalar type (Period)
    p = Period("2020-01", freq="M")
    result = arr == p
    expected = np.array([True, False, False])
    assert np.array_equal(result, expected)