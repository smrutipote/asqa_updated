import luigi
from luigi import parameter
import pytest


class TestTask(luigi.Task):
    param1 = luigi.Parameter()
    param2 = luigi.Parameter(significant=False)
    global_param = luigi.Parameter(is_global=True)
    
    def run(self):
        pass


class TestTaskWithOnlyGlobalParams(luigi.Task):
    global_param1 = luigi.Parameter(is_global=True)
    global_param2 = luigi.Parameter(is_global=True)
    
    def run(self):
        pass


class TestTaskWithMixedParams(luigi.Task):
    regular_param = luigi.Parameter()
    insignificant_param = luigi.Parameter(significant=False)
    global_param = luigi.Parameter(is_global=True)
    
    def run(self):
        pass


def test_positional_args_with_global_params():
    """Test that global parameters are excluded from positional parameter counting"""
    # This should work - only regular_param should count as positional
    task = TestTaskWithMixedParams("value1")
    assert task.regular_param == "value1"


def test_too_many_positional_args_with_global_params():
    """Test that providing too many positional args raises exception correctly"""
    # This should fail - only 1 positional parameter (regular_param) is expected
    # but we're providing 2 positional arguments
    with pytest.raises(parameter.UnknownParameterException) as exc_info:
        TestTaskWithMixedParams("value1", "value2")
    
    assert "takes at most 1 parameters (2 given)" in str(exc_info.value)


def test_task_with_only_global_params_no_positional_args():
    """Test that task with only global params accepts no positional args"""
    # This should work - no positional parameters expected
    task = TestTaskWithOnlyGlobalParams()
    assert task is not None


def test_task_with_only_global_params_with_positional_args():
    """Test that task with only global params rejects positional args"""
    # This should fail - no positional parameters expected
    with pytest.raises(parameter.UnknownParameterException) as exc_info:
        TestTaskWithOnlyGlobalParams("unexpected_arg")
    
    assert "takes at most 0 parameters (1 given)" in str(exc_info.value)


def test_significant_false_vs_global_distinction():
    """Test that significant=False and is_global=True are handled differently"""
    # The bug is that the code changed from checking p.significant to checking not p.is_global
    # This means parameters with significant=False but is_global=False should still be positional
    task = TestTask("arg1", "arg2")  # param1 and param2 should both accept positional args
    assert task.param1 == "arg1"
    assert task.param2 == "arg2"


def test_global_param_not_positional():
    """Test that global parameters cannot be set positionally"""
    # Only param1 and param2 should be positional, global_param should not be
    with pytest.raises(parameter.UnknownParameterException) as exc_info:
        TestTask("arg1", "arg2", "arg3")  # 3 args but only 2 positional params
    
    assert "takes at most 2 parameters (3 given)" in str(exc_info.value)