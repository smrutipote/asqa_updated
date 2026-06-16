import numpy as np
import pytest
from keras.preprocessing.sequence import TimeseriesGenerator


def test_timeseries_generator_start_index_greater_than_end_index():
    """Test that TimeseriesGenerator raises ValueError when start_index > end_index"""
    data = np.array([[i] for i in range(10)])
    targets = np.array([i for i in range(10)])
    
    with pytest.raises(ValueError, match=r'start_index\+length=.*>.*end_index=.*is disallowed'):
        TimeseriesGenerator(data, targets, length=3, start_index=8, end_index=5)


def test_timeseries_generator_length_calculation_off_by_one():
    """Test that __len__ method correctly calculates number of batches"""
    data = np.array([[i] for i in range(10)])
    targets = np.array([i for i in range(10)])
    
    # With the bug, this would return incorrect length
    generator = TimeseriesGenerator(data, targets, length=2, batch_size=1, 
                                  start_index=0, end_index=5)
    
    # Should be able to generate samples from indices 0,1,2,3,4,5
    # With length=2, valid starting positions are 0,1,2,3,4 (5 samples)
    # With batch_size=1, should have 5 batches
    expected_length = 5
    actual_length = len(generator)
    
    assert actual_length == expected_length, f"Expected {expected_length} batches, got {actual_length}"


def test_timeseries_generator_getitem_index_bounds_shuffle():
    """Test that __getitem__ with shuffle uses correct index bounds"""
    data = np.array([[i] for i in range(10)])
    targets = np.array([i for i in range(10)])
    
    generator = TimeseriesGenerator(data, targets, length=2, batch_size=3,
                                  start_index=2, end_index=7, shuffle=True)
    
    # Set seed for reproducible test
    np.random.seed(42)
    
    # Get a batch - this should not raise IndexError
    batch_x, batch_y = generator[0]
    
    # Verify we got the expected batch size
    assert len(batch_x) <= 3, f"Batch size should be at most 3, got {len(batch_x)}"
    assert len(batch_y) <= 3, f"Target batch size should be at most 3, got {len(batch_y)}"


def test_timeseries_generator_getitem_index_bounds_no_shuffle():
    """Test that __getitem__ without shuffle uses correct index bounds"""
    data = np.array([[i] for i in range(10)])
    targets = np.array([i for i in range(10)])
    
    generator = TimeseriesGenerator(data, targets, length=2, batch_size=2,
                                  start_index=1, end_index=6, shuffle=False)
    
    # Get first batch
    batch_x, batch_y = generator[0]
    
    # Should get samples starting at indices 1 and 2 (with stride=1)
    assert len(batch_x) == 2, f"Expected batch size 2, got {len(batch_x)}"
    assert len(batch_y) == 2, f"Expected target batch size 2, got {len(batch_y)}"
    
    # Verify the actual data values
    expected_x_shape = (2, 2, 1)  # batch_size, length, features
    assert batch_x.shape == expected_x_shape, f"Expected shape {expected_x_shape}, got {batch_x.shape}"


def test_timeseries_generator_edge_case_single_sample():
    """Test edge case where only one sample can be generated"""
    data = np.array([[i] for i in range(5)])
    targets = np.array([i for i in range(5)])
    
    # With length=3, start_index=0, end_index=2, only one sample possible (indices 0,1,2 -> target at 3)
    generator = TimeseriesGenerator(data, targets, length=3, batch_size=1,
                                  start_index=0, end_index=2)
    
    assert len(generator) == 1, f"Expected 1 batch, got {len(generator)}"
    
    batch_x, batch_y = generator[0]
    assert len(batch_x) == 1, f"Expected 1 sample, got {len(batch_x)}"
    assert batch_x[0].tolist() == [[0], [1], [2]], f"Unexpected sequence data: {batch_x[0].tolist()}"