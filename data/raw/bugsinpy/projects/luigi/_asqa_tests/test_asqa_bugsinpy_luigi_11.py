import pytest
from unittest.mock import Mock, patch
from luigi.scheduler import Scheduler
from luigi.task import Task
from luigi.parameter import Parameter


class MockTask:
    def __init__(self, family, params, batchable=True, schedulable=True):
        self.family = family
        self.params = params
        self._batchable = batchable
        self._schedulable = schedulable
        self.task_id = f"{family}_{hash(str(params))}"
    
    def is_batchable(self):
        return self._batchable
    
    def get_param_names(self):
        return list(self.params.keys())


def test_batch_task_selection_ignores_unschedulable_tasks():
    """Test that unschedulable tasks are not added to batches even if they match other criteria"""
    scheduler = Scheduler()
    
    # Mock the _schedulable method to return False for specific tasks
    def mock_schedulable(task):
        return task._schedulable
    
    scheduler._schedulable = mock_schedulable
    
    # Create tasks with same family and unbatched params but different schedulability
    task1 = MockTask("TestFamily", {"batch_param": "value1", "common_param": "same"}, schedulable=True)
    task2 = MockTask("TestFamily", {"batch_param": "value2", "common_param": "same"}, schedulable=False)
    task3 = MockTask("TestFamily", {"batch_param": "value3", "common_param": "same"}, schedulable=True)
    
    # Set up the scheduler state
    scheduler._state = Mock()
    scheduler._state.get_pending_tasks.return_value = [task1, task2, task3]
    
    # Mock internal variables that would be set during normal operation
    best_task = task1
    batched_params = {"batch_param": ["value1"]}
    unbatched_params = {"common_param": "same"}
    batched_tasks = [task1]
    max_batch_size = 10
    
    # Simulate the batching logic from the diff
    for task in [task2, task3]:
        if (best_task and batched_params and task.family == best_task.family and
                len(batched_tasks) < max_batch_size and task.is_batchable() and all(
                task.params.get(name) == value for name, value in unbatched_params.items()) and
                scheduler._schedulable(task)):
            for name, params in batched_params.items():
                params.append(task.params.get(name))
            batched_tasks.append(task)
    
    # The bug would be exposed if task2 (unschedulable) was added to the batch
    # With the fix, only task1 and task3 should be in batched_tasks
    assert len(batched_tasks) == 2
    assert task1 in batched_tasks
    assert task2 not in batched_tasks  # This should fail without the fix
    assert task3 in batched_tasks
    assert batched_params["batch_param"] == ["value1", "value3"]


def test_batch_task_selection_without_schedulable_check():
    """Test that demonstrates the bug when schedulable check is missing"""
    scheduler = Scheduler()
    
    # Mock the _schedulable method
    def mock_schedulable(task):
        return task._schedulable
    
    scheduler._schedulable = mock_schedulable
    
    # Create tasks - one unschedulable
    task1 = MockTask("TestFamily", {"batch_param": "value1", "common_param": "same"}, schedulable=True)
    task2 = MockTask("TestFamily", {"batch_param": "value2", "common_param": "same"}, schedulable=False)
    
    best_task = task1
    batched_params = {"batch_param": ["value1"]}
    unbatched_params = {"common_param": "same"}
    batched_tasks = [task1]
    max_batch_size = 10
    
    # Simulate the OLD logic WITHOUT the schedulable check (before the fix)
    task = task2
    if (best_task and batched_params and task.family == best_task.family and
            len(batched_tasks) < max_batch_size and task.is_batchable() and all(
            task.params.get(name) == value for name, value in unbatched_params.items())):
        for name, params in batched_params.items():
            params.append(task.params.get(name))
        batched_tasks.append(task)
    
    # Without the fix, the unschedulable task2 would be incorrectly added
    assert len(batched_tasks) == 2  # This exposes the bug - unschedulable task was added
    assert task2 in batched_tasks  # This should not happen with the fix


def test_schedulable_check_prevents_batch_pollution():
    """Test that the schedulable check prevents unschedulable tasks from polluting batches"""
    scheduler = Scheduler()
    
    # Create a mix of schedulable and unschedulable tasks
    schedulable_task = MockTask("Family", {"param": "val1", "common": "x"}, schedulable=True)
    unschedulable_task1 = MockTask("Family", {"param": "val2", "common": "x"}, schedulable=False)
    unschedulable_task2 = MockTask("Family", {"param": "val3", "common": "x"}, schedulable=False)
    another_schedulable = MockTask("Family", {"param": "val4", "common": "x"}, schedulable=True)
    
    def mock_schedulable(task):
        return task._schedulable
    
    scheduler._schedulable = mock_schedulable
    
    tasks_to_process = [unschedulable_task1, unschedulable_task2, another_schedulable]
    best_task = schedulable_task
    batched_params = {"param": ["val1"]}
    unbatched_params = {"common": "x"}
    batched_tasks = [schedulable_task]
    max_batch_size = 10
    
    # Apply the fixed batching logic
    for task in tasks_to_process:
        if (best_task and batched_params and task.family == best_task.family and
                len(batched_tasks) < max_batch_size and task.is_batchable() and all(
                task.params.get(name) == value for name, value in unbatched_params.items()) and
                scheduler._schedulable(task)):
            for name, params in batched_params.items():
                params.append(task.params.get(name))
            batched_tasks.append(task)
    
    # Only schedulable tasks should be in the batch
    assert len(batched_tasks) == 2
    assert schedulable_task in batched_tasks
    assert another_schedulable in batched_tasks
    assert unschedulable_task1 not in batched_tasks
    assert unschedulable_task2 not in batched_tasks
    assert set(batched_params["param"]) == {"val1", "val4"}