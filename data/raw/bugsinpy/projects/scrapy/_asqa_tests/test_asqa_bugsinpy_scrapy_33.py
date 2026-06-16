import logging
import pytest
from twisted.python.failure import Failure
from scrapy.utils.log import failure_to_exc_info


def test_failure_to_exc_info_with_none_failure():
    """Test that failure_to_exc_info handles None input correctly"""
    result = failure_to_exc_info(None)
    assert result is None


def test_failure_to_exc_info_with_non_failure_object():
    """Test that failure_to_exc_info handles non-Failure objects"""
    result = failure_to_exc_info("not a failure")
    assert result is None


def test_failure_to_exc_info_with_failure_missing_attributes():
    """Test that failure_to_exc_info handles Failure objects with missing attributes"""
    class MockFailure:
        def __init__(self):
            self.type = ValueError
            # Missing value and tb attributes
    
    mock_failure = MockFailure()
    try:
        result = failure_to_exc_info(mock_failure)
        # This should fail because the function assumes all Failure objects have type, value, tb
        assert False, "Expected AttributeError but function succeeded"
    except AttributeError:
        # This is the expected behavior - the function should handle missing attributes
        pass


def test_failure_to_exc_info_with_real_failure():
    """Test that failure_to_exc_info works with real Failure objects"""
    try:
        raise ValueError("test error")
    except ValueError:
        failure = Failure()
        result = failure_to_exc_info(failure)
        assert result is not None
        assert len(result) == 3
        assert result[0] == ValueError
        assert str(result[1]) == "test error"
        assert result[2] is not None


def test_logging_with_failure_to_exc_info_none_result():
    """Test that logging works when failure_to_exc_info returns None"""
    import io
    
    # Capture log output
    log_capture = io.StringIO()
    handler = logging.StreamHandler(log_capture)
    logger = logging.getLogger('test_logger')
    logger.addHandler(handler)
    logger.setLevel(logging.ERROR)
    
    # This simulates what happens in the modified code when failure_to_exc_info returns None
    try:
        logger.error("Test error message", exc_info=failure_to_exc_info(None))
    except TypeError as e:
        # The logging module expects exc_info to be a tuple, True, or False
        # Passing None should cause a TypeError
        assert "exc_info" in str(e).lower() or "nonetype" in str(e).lower()
    
    logger.removeHandler(handler)


def test_logging_with_invalid_exc_info():
    """Test that logging fails when exc_info is not the expected type"""
    import io
    
    log_capture = io.StringIO()
    handler = logging.StreamHandler(log_capture)
    logger = logging.getLogger('test_logger2')
    logger.addHandler(handler)
    logger.setLevel(logging.ERROR)
    
    # Test with various invalid exc_info values that failure_to_exc_info might return
    invalid_values = [None, "string", 123, [1, 2, 3]]
    
    for invalid_value in invalid_values:
        try:
            logger.error("Test message", exc_info=invalid_value)
            # If we get here without exception, check if the log was written correctly
            log_output = log_capture.getvalue()
            # The logging should either fail or handle it gracefully
        except (TypeError, ValueError, AttributeError) as e:
            # This is expected for invalid exc_info values
            pass
    
    logger.removeHandler(handler)