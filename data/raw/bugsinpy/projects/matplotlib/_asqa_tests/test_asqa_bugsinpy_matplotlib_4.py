import pytest
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np


def test_hlines_default_color_respects_rc_setting():
    """Test that hlines uses rc lines.color when colors=None (new default)"""
    # Set a non-black color as the default
    original_color = mpl.rcParams['lines.color']
    try:
        mpl.rcParams['lines.color'] = 'red'
        
        fig, ax = plt.subplots()
        lines = ax.hlines(y=1, xmin=0, xmax=1)
        
        # The line should be red, not black
        actual_color = lines.get_colors()[0]
        expected_color = mpl.colors.to_rgba('red')
        
        # Convert to comparable format
        if len(actual_color) == 3:
            actual_color = (*actual_color, 1.0)
        
        assert actual_color == expected_color, f"Expected red color {expected_color}, got {actual_color}"
        
    finally:
        mpl.rcParams['lines.color'] = original_color
        plt.close(fig)


def test_vlines_default_color_respects_rc_setting():
    """Test that vlines uses rc lines.color when colors=None (new default)"""
    # Set a non-black color as the default
    original_color = mpl.rcParams['lines.color']
    try:
        mpl.rcParams['lines.color'] = 'blue'
        
        fig, ax = plt.subplots()
        lines = ax.vlines(x=1, ymin=0, ymax=1)
        
        # The line should be blue, not black
        actual_color = lines.get_colors()[0]
        expected_color = mpl.colors.to_rgba('blue')
        
        # Convert to comparable format
        if len(actual_color) == 3:
            actual_color = (*actual_color, 1.0)
        
        assert actual_color == expected_color, f"Expected blue color {expected_color}, got {actual_color}"
        
    finally:
        mpl.rcParams['lines.color'] = original_color
        plt.close(fig)


def test_pyplot_hlines_default_color_respects_rc_setting():
    """Test that pyplot.hlines uses rc lines.color when colors=None (new default)"""
    original_color = mpl.rcParams['lines.color']
    try:
        mpl.rcParams['lines.color'] = 'green'
        
        lines = plt.hlines(y=1, xmin=0, xmax=1)
        
        # The line should be green, not black
        actual_color = lines.get_colors()[0]
        expected_color = mpl.colors.to_rgba('green')
        
        # Convert to comparable format
        if len(actual_color) == 3:
            actual_color = (*actual_color, 1.0)
        
        assert actual_color == expected_color, f"Expected green color {expected_color}, got {actual_color}"
        
    finally:
        mpl.rcParams['lines.color'] = original_color
        plt.close()


def test_pyplot_vlines_default_color_respects_rc_setting():
    """Test that pyplot.vlines uses rc lines.color when colors=None (new default)"""
    original_color = mpl.rcParams['lines.color']
    try:
        mpl.rcParams['lines.color'] = 'purple'
        
        lines = plt.vlines(x=1, ymin=0, ymax=1)
        
        # The line should be purple, not black
        actual_color = lines.get_colors()[0]
        expected_color = mpl.colors.to_rgba('purple')
        
        # Convert to comparable format
        if len(actual_color) == 3:
            actual_color = (*actual_color, 1.0)
        
        assert actual_color == expected_color, f"Expected purple color {expected_color}, got {actual_color}"
        
    finally:
        mpl.rcParams['lines.color'] = original_color
        plt.close()


def test_hlines_explicit_black_still_works():
    """Test that explicitly setting colors='k' still produces black lines"""
    original_color = mpl.rcParams['lines.color']
    try:
        mpl.rcParams['lines.color'] = 'red'  # Set different default
        
        fig, ax = plt.subplots()
        lines = ax.hlines(y=1, xmin=0, xmax=1, colors='k')
        
        # Should still be black despite rc setting
        actual_color = lines.get_colors()[0]
        expected_color = mpl.colors.to_rgba('black')
        
        if len(actual_color) == 3:
            actual_color = (*actual_color, 1.0)
        
        assert actual_color == expected_color, f"Expected black color {expected_color}, got {actual_color}"
        
    finally:
        mpl.rcParams['lines.color'] = original_color
        plt.close(fig)


def test_backward_compatibility_break():
    """Test that demonstrates the backward compatibility break"""
    # This test will fail if the old behavior (hardcoded 'k') is still in place
    # and pass if the new behavior (respecting rc) is implemented
    
    original_color = mpl.rcParams['lines.color']
    try:
        # Set rc color to something other than black
        mpl.rcParams['lines.color'] = 'orange'
        
        fig, ax = plt.subplots()
        lines = ax.hlines(y=1, xmin=0, xmax=1)  # No colors parameter specified
        
        actual_color = lines.get_colors()[0]
        black_color = mpl.colors.to_rgba('black')
        
        if len(actual_color) == 3:
            actual_color = (*actual_color, 1.0)
        
        # This assertion will fail if the old hardcoded 'k' behavior is still present
        assert actual_color != black_color, "Lines should not be black when rc lines.color is set to orange"
        
    finally:
        mpl.rcParams['lines.color'] = original_color
        plt.close(fig)