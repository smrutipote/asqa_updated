import pytest
from luigi.parameter import Parameter
from luigi.task import Task
from luigi import configuration


class TestParameter:
    
    def test_parse_from_input_with_task_name_calls_has_task_value(self):
        """Test that parse_from_input calls has_task_value with task_name parameter"""
        param = Parameter()
        
        # Mock the has_task_value method to track calls
        original_has_task_value = param.has_task_value
        call_args = []
        
        def mock_has_task_value(*args, **kwargs):
            call_args.append((args, kwargs))
            return False
        
        param.has_task_value = mock_has_task_value
        
        # Call parse_from_input with task_name
        try:
            param.parse_from_input("test_param", None, task_name="TestTask")
        except:
            pass  # We expect this to fail, we're just checking the call
        
        # Verify has_task_value was called with correct parameters
        assert len(call_args) > 0
        args, kwargs = call_args[0]
        assert kwargs.get('param_name') == 'test_param'
        assert kwargs.get('task_name') == 'TestTask'

    def test_parse_from_input_with_task_name_calls_task_value(self):
        """Test that parse_from_input calls task_value with task_name parameter"""
        param = Parameter()
        
        # Mock has_task_value to return True
        param.has_task_value = lambda *args, **kwargs: True
        
        # Mock task_value to track calls
        call_args = []
        def mock_task_value(*args, **kwargs):
            call_args.append((args, kwargs))
            return "test_value"
        
        param.task_value = mock_task_value
        
        # Call parse_from_input with task_name
        result = param.parse_from_input("test_param", None, task_name="TestTask")
        
        # Verify task_value was called with correct parameters
        assert len(call_args) > 0
        args, kwargs = call_args[0]
        assert kwargs.get('param_name') == 'test_param'
        assert kwargs.get('task_name') == 'TestTask'
        assert result == "test_value"

    def test_add_to_parser_description_with_task_name(self):
        """Test that add_to_parser calls has_task_value and task_value with task_name"""
        param = Parameter()
        
        # Mock has_task_value to return True
        param.has_task_value = lambda *args, **kwargs: True
        
        # Mock task_value to track calls
        call_args = []
        def mock_task_value(*args, **kwargs):
            call_args.append((args, kwargs))
            return "test_default"
        
        param.task_value = mock_task_value
        
        # Create a mock parser
        class MockParser:
            def add_argument(self, *args, **kwargs):
                pass
        
        parser = MockParser()
        
        # Call add_to_parser with task_name
        param.add_to_parser(parser, "test_param", "TestTask")
        
        # Verify task_value was called with correct parameters
        assert len(call_args) > 0
        args, kwargs = call_args[0]
        assert kwargs.get('param_name') == 'test_param'
        assert kwargs.get('task_name') == 'TestTask'

    def test_set_from_args_passes_task_name_to_parse_from_input(self):
        """Test that set_from_args passes task_name to parse_from_input"""
        param = Parameter()
        
        # Mock parse_from_input to track calls
        call_args = []
        original_parse = param.parse_from_input
        
        def mock_parse_from_input(*args, **kwargs):
            call_args.append((args, kwargs))
            return original_parse(*args, **kwargs)
        
        param.parse_from_input = mock_parse_from_input
        
        # Create mock args object
        class MockArgs:
            def __init__(self):
                self.TestTask_test_param = "test_value"
        
        args = MockArgs()
        params = {}
        
        # Call set_from_args
        param.set_from_args("test_param", "TestTask", args, params)
        
        # Verify parse_from_input was called with task_name
        assert len(call_args) > 0
        args_tuple, kwargs = call_args[0]
        assert len(args_tuple) >= 2
        assert args_tuple[0] == "test_param"
        assert args_tuple[1] == "test_value"
        assert kwargs.get('task_name') == 'TestTask'

    def test_set_global_from_args_passes_task_name_to_parse_from_input(self):
        """Test that set_global_from_args passes task_name to parse_from_input"""
        param = Parameter()
        
        # Mock parse_from_input to track calls
        call_args = []
        original_parse = param.parse_from_input
        
        def mock_parse_from_input(*args, **kwargs):
            call_args.append((args, kwargs))
            return original_parse(*args, **kwargs)
        
        param.parse_from_input = mock_parse_from_input
        
        # Create mock args object
        class MockArgs:
            def __init__(self):
                self.test_param = "test_value"
        
        args = MockArgs()
        
        # Call set_global_from_args
        param.set_global_from_args("test_param", "TestTask", args)
        
        # Verify parse_from_input was called with task_name
        assert len(call_args) > 0
        args_tuple, kwargs = call_args[0]
        assert len(args_tuple) >= 2
        assert args_tuple[0] == "test_param"
        assert args_tuple[1] == "test_value"
        assert kwargs.get('task_name') == 'TestTask'