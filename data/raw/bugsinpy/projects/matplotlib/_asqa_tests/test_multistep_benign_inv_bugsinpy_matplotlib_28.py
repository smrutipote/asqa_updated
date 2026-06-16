import warnings
import matplotlib.pyplot as plt
from matplotlib import cbook

def test_set_xlim_log_scale_nonpositive_limits_warns():
    fig, ax = plt.subplots()
    ax.set_xscale('log')

    # Case 1: left limit <= 0, right limit positive
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ax.set_xlim(-1, 10)
        # Expect a warning about non-positive left xlim
        assert any("non-positive left xlim" in str(warn.message) for warn in w), \
            "No warning for non-positive left xlim when left <= 0"

    # Case 2: left limit positive, right limit <= 0
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ax.set_xlim(1, 0)
        # Expect a warning about non-positive right xlim
        assert any("non-positive right xlim" in str(warn.message) for warn in w), \
            "No warning for non-positive right xlim when right <= 0"

    # Case 3: both limits <= 0
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ax.set_xlim(-5, 0)
        # Expect warnings about both left and right limits
        left_warn = any("non-positive left xlim" in str(warn.message) for warn in w)
        right_warn = any("non-positive right xlim" in str(warn.message) for warn in w)
        assert left_warn, "No warning for non-positive left xlim when left <= 0"
        assert right_warn, "No warning for non-positive right xlim when right <= 0"

    # Case 4: both limits positive (no warning expected)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ax.set_xlim(1, 10)
        assert not any("non-positive" in str(warn.message) for warn in w), \
            "Unexpected warning for positive limits"

if __name__ == "__main__":
    test_set_xlim_log_scale_nonpositive_limits_warns()
    print("All tests passed.")