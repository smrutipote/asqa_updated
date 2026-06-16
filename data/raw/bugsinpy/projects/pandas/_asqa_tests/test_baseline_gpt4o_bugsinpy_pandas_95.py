import pytest
import pandas as pd
from pandas import Period

def test_period_comparison_with_int():
    # Create a Period array
    p = pd.period_range('2020-01', periods=3, freq='M')
    # Compare Period array with an integer
    # Before the patch, this comparison used to convert int to Period
    # After the patch, this should raise TypeError or return False
    with pytest.raises(TypeError):
        _ = p == 1

    # Also test that comparison with a valid Period string works
    assert (p == '2020-01').any() is True

    # Test comparison with a Period scalar
    assert (p == Period('2020-01', freq='M')).any() is True

    # Test comparison with NaT
    assert (p == pd.NaT).any() is False

if __name__ == '__main__':
    pytest.main([__file__])