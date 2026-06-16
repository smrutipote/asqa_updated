import pytest
import sys
import os

# Add the tornado directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from tornado.httputil import url_concat


def test_url_concat_with_none_args():
    """Test that url_concat handles None args parameter correctly"""
    url = "http://example.com/foo"
    result = url_concat(url, None)
    assert result == url


def test_url_concat_with_none_args_existing_query():
    """Test that url_concat handles None args with existing query parameters"""
    url = "http://example.com/foo?existing=param"
    result = url_concat(url, None)
    assert result == url


def test_url_concat_with_empty_list():
    """Test that url_concat behaves differently with empty list vs None"""
    url = "http://example.com/foo"
    result_none = url_concat(url, None)
    result_empty = url_concat(url, [])
    # These should be the same after the fix, but might differ in buggy implementation
    assert result_none == url
    assert result_empty == url


def test_url_concat_none_vs_empty_dict():
    """Test that url_concat behaves consistently with None vs empty dict"""
    url = "http://example.com/foo?a=b"
    result_none = url_concat(url, None)
    result_empty_dict = url_concat(url, {})
    # Both should return the original URL unchanged
    assert result_none == url
    assert result_empty_dict == url


def test_url_concat_none_args_preserves_fragments():
    """Test that None args preserves URL fragments"""
    url = "http://example.com/foo#fragment"
    result = url_concat(url, None)
    assert result == url
    assert "#fragment" in result


def test_url_concat_none_args_type_error_before_fix():
    """Test that would fail before the None check was added"""
    url = "http://example.com/foo"
    # This test expects the function to handle None gracefully
    # Without the fix, this might raise TypeError or AttributeError
    try:
        result = url_concat(url, None)
        # If we get here, the fix is working
        assert result == url
    except (TypeError, AttributeError):
        # This would happen in the buggy version
        pytest.fail("url_concat should handle None args gracefully")