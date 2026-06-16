import pytest
import numpy as np
import multiprocessing
import threading
import time
from keras.utils.data_utils import GeneratorEnqueuer, OrderedEnqueuer
from keras.utils import Sequence


def test_generator_enqueuer_exception_propagation_multiprocessing():
    """Test that exceptions in generator are properly propagated in multiprocessing mode"""
    
    def failing_generator():
        yield np.array([1, 2, 3])
        yield np.array([4, 5, 6])
        raise ValueError("Test exception from generator")
    
    enqueuer = GeneratorEnqueuer(failing_generator(), use_multiprocessing=True)
    enqueuer.start(workers=2, max_queue_size=10)
    
    results = []
    with pytest.raises(ValueError, match="Test exception from generator"):
        for item in enqueuer.get():
            results.append(item)
    
    enqueuer.stop()
    assert len(results) == 2


def test_generator_enqueuer_exception_propagation_threading():
    """Test that exceptions in generator are properly propagated in threading mode"""
    
    def failing_generator():
        yield np.array([1, 2, 3])
        yield np.array([4, 5, 6])
        raise RuntimeError("Test exception from generator")
    
    enqueuer = GeneratorEnqueuer(failing_generator(), use_multiprocessing=False)
    enqueuer.start(workers=2, max_queue_size=10)
    
    results = []
    with pytest.raises(RuntimeError, match="Test exception from generator"):
        for item in enqueuer.get():
            results.append(item)
    
    enqueuer.stop()
    assert len(results) == 2


def test_generator_enqueuer_queue_format_multiprocessing():
    """Test that queue items have correct (success, value) format in multiprocessing"""
    
    def simple_generator():
        yield np.array([1, 2, 3])
        yield np.array([4, 5, 6])
    
    enqueuer = GeneratorEnqueuer(simple_generator(), use_multiprocessing=True)
    enqueuer.start(workers=1, max_queue_size=10)
    
    # Give time for items to be queued
    time.sleep(0.1)
    
    # Directly check queue format - should be (True, value) tuples
    queue_items = []
    while not enqueuer.queue.empty():
        item = enqueuer.queue.get()
        queue_items.append(item)
        assert isinstance(item, tuple)
        assert len(item) == 2
        assert item[0] is True  # success flag
    
    enqueuer.stop()
    assert len(queue_items) == 2


def test_generator_enqueuer_manager_cleanup():
    """Test that multiprocessing manager is properly cleaned up"""
    
    def simple_generator():
        yield np.array([1, 2, 3])
    
    enqueuer = GeneratorEnqueuer(simple_generator(), use_multiprocessing=True)
    enqueuer.start(workers=1, max_queue_size=10)
    
    # Manager should be created
    assert enqueuer._manager is not None
    
    # Consume the generator
    list(enqueuer.get())
    
    enqueuer.stop()
    
    # Manager should be cleaned up
    assert enqueuer._manager is None


def test_ordered_enqueuer_exception_chaining():
    """Test that OrderedEnqueuer properly chains exceptions with six.raise_from"""
    
    class FailingSequence(Sequence):
        def __len__(self):
            return 3
        
        def __getitem__(self, idx):
            if idx < 2:
                return np.array([idx])
            raise IndexError("Test exception from sequence")
    
    sequence = FailingSequence()
    enqueuer = OrderedEnqueuer(sequence, use_multiprocessing=False)
    enqueuer.start(workers=1, max_queue_size=10)
    
    results = []
    with pytest.raises(StopIteration) as exc_info:
        for item in enqueuer.get():
            results.append(item)
    
    # Check that the original exception is chained
    assert exc_info.value.__cause__ is not None
    assert isinstance(exc_info.value.__cause__, IndexError)
    assert "Test exception from sequence" in str(exc_info.value.__cause__)
    
    enqueuer.stop()
    assert len(results) == 2


def test_generator_enqueuer_exception_after_stop():
    """Test that exceptions are still propagated even after enqueuer stops running"""
    
    def slow_failing_generator():
        yield np.array([1])
        time.sleep(0.1)  # Ensure exception happens after some processing
        raise KeyError("Delayed exception")
    
    enqueuer = GeneratorEnqueuer(slow_failing_generator(), use_multiprocessing=False)
    enqueuer.start(workers=1, max_queue_size=10)
    
    # Get first item
    generator = enqueuer.get()
    first_item = next(generator)
    assert np.array_equal(first_item, np.array([1]))
    
    # Exception should still be raised for subsequent items
    with pytest.raises(KeyError, match="Delayed exception"):
        next(generator)
    
    enqueuer.stop()


def test_generator_enqueuer_traceback_handling():
    """Test that tracebacks are properly handled in multiprocessing mode"""
    
    def failing_generator():
        yield np.array([1])
        # Create a nested call to test traceback handling
        def inner_function():
            raise AttributeError("Nested exception")
        inner_function()
    
    enqueuer = GeneratorEnqueuer(failing_generator(), use_multiprocessing=True)
    enqueuer.start(workers=1, max_queue_size=10)
    
    results = []
    with pytest.raises(AttributeError, match="Nested exception"):
        for item in enqueuer.get():
            results.append(item)
    
    enqueuer.stop()
    assert len(results) == 1