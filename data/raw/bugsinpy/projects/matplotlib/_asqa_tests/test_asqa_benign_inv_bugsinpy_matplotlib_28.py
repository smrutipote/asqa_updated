import pytest
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.axes
import warnings


def test_set_xlim_log_scale_positive_left_negative_right():
    """Test that setting xlim with positive left and negative right on log scale handles correctly"""
    fig, ax = plt.subplots()
    ax.set_xscale('log')
    
    # This should trigger the bug - with positive left but negative right
    # The old code would check both left <= 0 OR right <= 0 in one condition
    # The new code only checks left <= 0 inside the log scale check
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ax.set_xlim(1, -1)  # positive left, negative right
        
        # The bug is that the new code doesn't warn about negative right limit
        # because it only checks left <= 0, not right <= 0
        warning_messages = [str(warning.message) for warning in w]
        
        # Should warn about negative right limit but won't due to the bug
        right_warnings = [msg for msg in warning_messages if 'right xlim' in msg and 'non-positive' in msg]
        assert len(right_warnings) > 0, "Should warn about non-positive right xlim on log scale"


def test_set_xlim_log_scale_both_negative():
    """Test that setting xlim with both negative values on log scale warns appropriately"""
    fig, ax = plt.subplots()
    ax.set_xscale('log')
    
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ax.set_xlim(-2, -1)  # both negative
        
        warning_messages = [str(warning.message) for warning in w]
        
        # Should warn about left limit
        left_warnings = [msg for msg in warning_messages if 'left xlim' in msg and 'non-positive' in msg]
        assert len(left_warnings) > 0, "Should warn about non-positive left xlim on log scale"
        
        # Should also warn about right limit but won't due to the bug
        right_warnings = [msg for msg in warning_messages if 'right xlim' in msg and 'non-positive' in msg]
        assert len(right_warnings) > 0, "Should warn about non-positive right xlim on log scale"


def test_set_xlim_log_scale_zero_right():
    """Test that setting xlim with zero right value on log scale warns"""
    fig, ax = plt.subplots()
    ax.set_xscale('log')
    
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ax.set_xlim(1, 0)  # positive left, zero right
        
        warning_messages = [str(warning.message) for warning in w]
        
        # Should warn about zero right limit but won't due to the bug
        right_warnings = [msg for msg in warning_messages if 'right xlim' in msg and 'non-positive' in msg]
        assert len(right_warnings) > 0, "Should warn about non-positive (zero) right xlim on log scale"


def test_set_xlim_log_scale_partial_none_values():
    """Test setting xlim with None values on log scale"""
    fig, ax = plt.subplots()
    ax.set_xscale('log')
    ax.set_xlim(0.1, 10)  # Set initial valid limits
    
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        # Set only right to negative, left stays as previous value
        ax.set_xlim(None, -5)
        
        warning_messages = [str(warning.message) for warning in w]
        
        # Should warn about negative right limit but won't due to the bug
        right_warnings = [msg for msg in warning_messages if 'right xlim' in msg and 'non-positive' in msg]
        assert len(right_warnings) > 0, "Should warn about non-positive right xlim when setting partial limits on log scale"