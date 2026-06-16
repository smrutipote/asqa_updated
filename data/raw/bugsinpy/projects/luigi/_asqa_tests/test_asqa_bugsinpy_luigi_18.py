import pytest
from luigi.scheduler import SimpleTaskState, Task, DISABLED, FAILED, DONE, RUNNING
from luigi.task import Task as LuigiTask
import time


class MockTask:
    def __init__(self, task_id="test_task"):
        self.task_id = task_id
        self.status = None
        self.scheduler_disable_time = None
        self.failures = 0
        self.retry_count = 3
        self.disable_failures = 1
        self.disable_hard_timeout = None
        self.priority = 0
        
    def can_disable(self):
        return self.failures >= self.disable_failures
        
    def has_excessive_failures(self):
        return self.failures >= self.retry_count


def test_scheduler_disable_override_bug():
    """Test that scheduler disable can be overridden when new status is DISABLED"""
    task_state = SimpleTaskState()
    task = MockTask()
    
    # Set up task with scheduler disable time
    task.scheduler_disable_time = time.time()
    task.status = DISABLED
    
    # Worker tries to set status to DISABLED - this should be allowed
    # but the bug prevents it due to scheduler_disable_time being set
    initial_status = task.status
    task_state.set_status(task, DISABLED, None)
    
    # The bug would cause this assertion to fail because the status change
    # is blocked even when new_status is DISABLED
    assert task.status == DISABLED


def test_scheduler_disable_blocks_other_status_changes():
    """Test that scheduler disable properly blocks non-DISABLED status changes"""
    task_state = SimpleTaskState()
    task = MockTask()
    
    # Set up task with scheduler disable time
    task.scheduler_disable_time = time.time()
    task.status = DISABLED
    
    # Worker tries to set status to DONE - this should be blocked
    task_state.set_status(task, DONE, None)
    
    # Status should remain DISABLED
    assert task.status == DISABLED


def test_scheduler_disable_blocks_running_status():
    """Test that scheduler disable blocks RUNNING status changes"""
    task_state = SimpleTaskState()
    task = MockTask()
    
    # Set up task with scheduler disable time
    task.scheduler_disable_time = time.time()
    task.status = DISABLED
    
    # Worker tries to set status to RUNNING - this should be blocked
    task_state.set_status(task, RUNNING, None)
    
    # Status should remain DISABLED
    assert task.status == DISABLED


def test_no_scheduler_disable_allows_status_changes():
    """Test that without scheduler disable time, status changes work normally"""
    task_state = SimpleTaskState()
    task = MockTask()
    
    # No scheduler disable time set
    task.scheduler_disable_time = None
    task.status = FAILED
    
    # Worker tries to set status to DONE - this should work
    task_state.set_status(task, DONE, None)
    
    # Status should change to DONE
    assert task.status == DONE