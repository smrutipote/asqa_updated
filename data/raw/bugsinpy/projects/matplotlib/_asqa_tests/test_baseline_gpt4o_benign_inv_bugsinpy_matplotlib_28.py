import matplotlib.pyplot as plt
import matplotlib.cbook as cbook
import warnings
import pytest

# Test to check behavior of set_xlim with log scale and non-positive limits

def test_set_xlim_log_scale_non_positive():
    fig, ax = plt.subplots()
    ax.set_xscale('log')

    # Capture warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        # Setting left limit to zero should trigger a warning
        ax.set_xlim(left=0, right=10)

        # Check that a warning was raised
        assert any('Attempted to set non-positive left xlim' in str(warn.message) for warn in w), \
            "Expected warning for non-positive left xlim not raised"

    # Setting left limit to positive value should not warn
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ax.set_xlim(left=1, right=10)
        assert not any('Attempted to set non-positive left xlim' in str(warn.message) for warn in w), \
            "Unexpected warning for positive left xlim"

    plt.close(fig)

if __name__ == '__main__':
    pytest.main([__file__])
