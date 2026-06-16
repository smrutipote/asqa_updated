import pytest
from tqdm import tqdm
import io
import sys


def test_total_attribute_when_disabled_with_iterable():
    """Test that total is properly set when tqdm is disabled but has an iterable."""
    # Create a list with known length
    test_list = [1, 2, 3, 4, 5]
    
    # Create tqdm with disable=True and an iterable
    pbar = tqdm(test_list, disable=True)
    
    # The total should be set to the length of the iterable
    assert pbar.total == 5, f"Expected total=5, got total={pbar.total}"


def test_total_attribute_when_disabled_with_explicit_total():
    """Test that explicit total is preserved when tqdm is disabled."""
    test_list = [1, 2, 3, 4, 5]
    
    # Create tqdm with disable=True, an iterable, and explicit total
    pbar = tqdm(test_list, total=10, disable=True)
    
    # The explicit total should be preserved
    assert pbar.total == 10, f"Expected total=10, got total={pbar.total}"


def test_total_attribute_when_disabled_no_iterable():
    """Test that total remains None when disabled with no iterable."""
    # Create tqdm with disable=True and no iterable
    pbar = tqdm(disable=True)
    
    # The total should remain None
    assert pbar.total is None, f"Expected total=None, got total={pbar.total}"


def test_total_attribute_when_disabled_with_non_len_iterable():
    """Test that total is None when disabled with an iterable that has no len()."""
    # Create an iterator that doesn't support len()
    def test_generator():
        yield 1
        yield 2
        yield 3
    
    # Create tqdm with disable=True and a generator
    pbar = tqdm(test_generator(), disable=True)
    
    # The total should be None since generator doesn't have len()
    assert pbar.total is None, f"Expected total=None, got total={pbar.total}"


def test_total_consistency_disabled_vs_enabled():
    """Test that total behavior is consistent between disabled and enabled tqdm."""
    test_list = [1, 2, 3, 4, 5]
    
    # Create disabled tqdm
    pbar_disabled = tqdm(test_list, disable=True)
    
    # Create enabled tqdm with same parameters but redirect output
    with io.StringIO() as buf:
        pbar_enabled = tqdm(test_list, disable=False, file=buf)
        
        # Both should have the same total
        assert pbar_disabled.total == pbar_enabled.total, \
            f"Disabled total={pbar_disabled.total}, enabled total={pbar_enabled.total}"


def test_total_attribute_access_after_init_when_disabled():
    """Test that total attribute can be safely accessed after initialization when disabled."""
    test_list = list(range(100))
    
    # Create disabled tqdm
    pbar = tqdm(test_list, disable=True)
    
    # Access total multiple times to ensure it's stable
    first_access = pbar.total
    second_access = pbar.total
    
    assert first_access == second_access == 100, \
        f"Total attribute unstable: first={first_access}, second={second_access}"


def test_total_with_disable_auto_detection():
    """Test total setting when disable is auto-detected (None)."""
    test_list = [1, 2, 3, 4, 5]
    
    # Redirect to a non-tty file to trigger auto-disable
    with io.StringIO() as buf:
        pbar = tqdm(test_list, disable=None, file=buf)
        
        # Total should still be set correctly
        assert pbar.total == 5, f"Expected total=5, got total={pbar.total}"