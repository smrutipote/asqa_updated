import pytest
import luigi
from luigi.execution_summary import _partition_tasks, _summary_format
from luigi.worker import Worker
from luigi.scheduler import Scheduler
from unittest.mock import Mock, MagicMock


def test_failed_then_completed_task_classification():
    """Test that a task that failed then completed is properly classified"""
    
    # Create mock worker with task history showing a task that failed then completed
    worker = Mock()
    
    # Create mock tasks
    task1 = Mock()
    task1.__str__ = lambda: "Task1"
    task1.__repr__ = lambda: "Task1"
    task1._requires = lambda: []
    
    # Task history: task failed first, then completed
    task_history = [
        (task1, 'FAILED', False),
        (task1, 'DONE', False)
    ]
    
    # Mock pending tasks (task was pending at some point)
    pending_tasks = {task1}
    
    worker.get_task_history.return_value = task_history
    worker._scheduled_tasks = pending_tasks
    
    # Call the function under test
    set_tasks = _partition_tasks(worker)
    
    # The bug: task should be in "completed" and "ever_failed" but NOT in "failed"
    # If bug exists, task will be in "failed" even though it completed
    assert task1 in set_tasks["completed"], "Task should be in completed set"
    assert task1 in set_tasks["ever_failed"], "Task should be in ever_failed set"
    assert task1 not in set_tasks["failed"], "Task should NOT be in failed set since it completed"


def test_summary_format_with_retry_success():
    """Test that summary format shows success smiley when failed tasks eventually succeeded"""
    
    # Create mock worker
    worker = Mock()
    
    # Create task sets representing a scenario where tasks failed but then succeeded
    set_tasks = {
        "already_done": set(),
        "completed": set(),
        "ever_failed": {"Task1"},  # Task failed at some point
        "failed": set(),  # But it's not in current failed set (it succeeded on retry)
        "scheduling_error": set(),
        "still_pending": set(),
        "still_pending_ext": set(),
        "still_pending_not_ext": set(),
        "run_by_other_worker": set(),
        "upstream_failure": set(),
        "upstream_missing_dependency": set(),
        "upstream_disabled": set()
    }
    
    # Call summary format
    summary = _summary_format(set_tasks, worker)
    
    # The bug: should show happy smiley ":)" since failed tasks eventually succeeded
    # If bug exists, it might show sad smiley ":(" or wrong reason
    assert ":)" in summary, "Should show happy smiley when failed tasks eventually succeeded"
    assert "suceeded in a retry" in summary, "Should mention retry success"


def test_upstream_failure_detection_uses_ever_failed():
    """Test that upstream failure detection correctly uses ever_failed instead of failed"""
    
    # Create mock tasks with dependency relationship
    upstream_task = Mock()
    upstream_task.__str__ = lambda: "UpstreamTask"
    upstream_task.__repr__ = lambda: "UpstreamTask"
    upstream_task._requires = lambda: []
    
    downstream_task = Mock()
    downstream_task.__str__ = lambda: "DownstreamTask"
    downstream_task.__repr__ = lambda: "DownstreamTask"
    downstream_task._requires = lambda: [upstream_task]
    
    # Create worker with task history
    worker = Mock()
    task_history = [
        (upstream_task, 'FAILED', False),
        (upstream_task, 'DONE', False),  # Failed then succeeded
        (downstream_task, 'PENDING', False)
    ]
    
    pending_tasks = {upstream_task, downstream_task}
    worker.get_task_history.return_value = task_history
    worker._scheduled_tasks = pending_tasks
    
    # Get partitioned tasks
    set_tasks = _partition_tasks(worker)
    
    # The bug: downstream task should be marked as upstream_failure because
    # upstream task was ever_failed, even though it's not currently failed
    assert downstream_task in set_tasks["upstream_failure"], "Downstream task should be marked as upstream failure when upstream ever failed"