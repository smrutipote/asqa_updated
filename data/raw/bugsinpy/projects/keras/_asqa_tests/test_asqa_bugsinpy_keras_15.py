import pytest
import os
import tempfile
import csv
import six
from keras.callbacks import CSVLogger
import numpy as np

def test_csv_logger_unicode_fieldnames_python2():
    """Test that CSVLogger handles unicode fieldnames correctly in Python 2"""
    if not six.PY2:
        pytest.skip("This test is only relevant for Python 2")
    
    # Create a temporary file
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv') as f:
        temp_filename = f.name
    
    try:
        # Create CSVLogger with unicode metric names
        logger = CSVLogger(temp_filename)
        
        # Simulate training begin
        logger.on_train_begin()
        
        # Simulate epoch end with unicode metric names
        logs = {
            u'loss': 0.5,
            u'accuracy': 0.8,
            u'val_loss': 0.6,
            u'val_accuracy': 0.75
        }
        
        # This should trigger the bug - fieldnames should be unicode in Python 2
        logger.on_epoch_end(0, logs)
        logger.on_epoch_end(1, logs)
        
        # Close the logger
        logger.on_train_end()
        
        # Read back the CSV file and verify it was written correctly
        with open(temp_filename, 'r') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            
        # Verify we have the expected number of rows
        assert len(rows) == 2
        
        # Verify the fieldnames are present and correct
        expected_fields = ['epoch', 'loss', 'accuracy', 'val_loss', 'val_accuracy']
        for field in expected_fields:
            assert field in rows[0]
            
        # Verify the data
        assert rows[0]['epoch'] == '0'
        assert float(rows[0]['loss']) == 0.5
        assert float(rows[0]['accuracy']) == 0.8
        
    finally:
        # Clean up
        if os.path.exists(temp_filename):
            os.unlink(temp_filename)

def test_csv_logger_newline_handling_python3():
    """Test that CSVLogger handles newlines correctly in Python 3"""
    if six.PY2:
        pytest.skip("This test is only relevant for Python 3")
    
    # Create a temporary file
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv') as f:
        temp_filename = f.name
    
    try:
        # Create CSVLogger
        logger = CSVLogger(temp_filename)
        
        # Simulate training begin
        logger.on_train_begin()
        
        # Simulate epoch end
        logs = {
            'loss': 0.5,
            'accuracy': 0.8
        }
        
        logger.on_epoch_end(0, logs)
        logger.on_train_end()
        
        # Read the raw file content to check newline handling
        with open(temp_filename, 'rb') as f:
            content = f.read()
            
        # In Python 3, we should have proper newline handling
        # The file should not have extra carriage returns
        lines = content.decode('utf-8').split('\n')
        
        # Should have header + data + empty line at end
        assert len(lines) >= 2
        
        # Verify no extra carriage returns
        for line in lines[:-1]:  # Skip last empty line
            assert '\r' not in line
            
    finally:
        # Clean up
        if os.path.exists(temp_filename):
            os.unlink(temp_filename)

def test_csv_logger_file_opening_modes():
    """Test that CSVLogger opens files with correct modes and arguments"""
    # Create a temporary file
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv') as f:
        temp_filename = f.name
    
    try:
        # Test append mode
        logger1 = CSVLogger(temp_filename, append=True)
        logger1.on_train_begin()
        logger1.on_epoch_end(0, {'loss': 0.5})
        logger1.on_train_end()
        
        # Test write mode (should overwrite)
        logger2 = CSVLogger(temp_filename, append=False)
        logger2.on_train_begin()
        logger2.on_epoch_end(0, {'accuracy': 0.8})
        logger2.on_train_end()
        
        # Read back and verify only the second logger's data exists
        with open(temp_filename, 'r') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            
        assert len(rows) == 1
        assert 'accuracy' in rows[0]
        assert 'loss' not in rows[0]
        
    finally:
        # Clean up
        if os.path.exists(temp_filename):
            os.unlink(temp_filename)