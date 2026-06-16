import pytest
import logging
from unittest.mock import patch
import luigi.task_register


def test_logger_initialization_creates_correct_logger():
    """Test that the logger is initialized with the correct name"""
    # Access the logger that was created during module import
    logger = luigi.task_register.logger
    
    # Verify the logger name is exactly what was specified
    assert logger.name == 'luigi-interface'
    
    # Verify it's actually a Logger instance
    assert isinstance(logger, logging.Logger)


def test_logger_hierarchy_and_propagation():
    """Test that the logger follows proper hierarchy"""
    logger = luigi.task_register.logger
    
    # The logger should propagate to parent loggers by default
    assert logger.propagate is True
    
    # Test that the logger is properly positioned in the hierarchy
    assert logger.parent.name == 'root' or logger.parent is logging.getLogger()


def test_logger_level_inheritance():
    """Test that logger inherits level from parent when not explicitly set"""
    logger = luigi.task_register.logger
    
    # Initially should inherit from parent (typically WARNING)
    root_logger = logging.getLogger()
    original_level = root_logger.level
    
    try:
        # Set root logger to a specific level
        root_logger.setLevel(logging.ERROR)
        
        # Our logger should inherit this level if not explicitly set
        effective_level = logger.getEffectiveLevel()
        assert effective_level == logging.ERROR
        
    finally:
        # Restore original level
        root_logger.setLevel(original_level)


def test_logger_can_log_messages():
    """Test that the logger can actually log messages"""
    logger = luigi.task_register.logger
    
    with patch('logging.Logger._log') as mock_log:
        logger.info("Test message")
        
        # Verify that _log was called with correct parameters
        mock_log.assert_called_once()
        args = mock_log.call_args[0]
        assert args[0] == logging.INFO  # level
        assert "Test message" in str(args[1])  # message


def test_module_import_creates_logger_once():
    """Test that importing the module multiple times doesn't create multiple loggers"""
    # Get reference to current logger
    logger1 = luigi.task_register.logger
    
    # Force reimport (this simulates the module being imported again)
    import importlib
    importlib.reload(luigi.task_register)
    
    logger2 = luigi.task_register.logger
    
    # Both should reference the same logger object due to logging module's caching
    assert logger1.name == logger2.name
    assert logger1 is logger2


def test_logger_name_typo_detection():
    """Test that detects if there's a typo in the logger name"""
    logger = luigi.task_register.logger
    
    # This test will fail if there's a typo in 'luigi-interface'
    # Common typos might be 'luigi_interface', 'luigi.interface', etc.
    expected_name = 'luigi-interface'
    actual_name = logger.name
    
    # Check character by character to help identify typos
    assert len(actual_name) == len(expected_name), f"Length mismatch: expected {len(expected_name)}, got {len(actual_name)}"
    
    for i, (expected_char, actual_char) in enumerate(zip(expected_name, actual_name)):
        assert actual_char == expected_char, f"Character mismatch at position {i}: expected '{expected_char}', got '{actual_char}'"
    
    assert actual_name == expected_name