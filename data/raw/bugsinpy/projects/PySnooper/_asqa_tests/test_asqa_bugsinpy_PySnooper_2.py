import pytest
import pysnooper
import os
import sys
import io
from contextlib import redirect_stdout


def test_custom_repr_single_tuple_handling():
    """Test that custom_repr handles single tuple correctly without double wrapping"""
    
    class CustomClass:
        def __init__(self, value):
            self.value = value
    
    def custom_repr_func(obj):
        return f"CUSTOM[{obj.value}]"
    
    # This should work - single tuple should be wrapped automatically
    custom_repr = (CustomClass, custom_repr_func)
    
    output = io.StringIO()
    
    @pysnooper.snoop(output=output, custom_repr=custom_repr)
    def test_function():
        obj = CustomClass(42)
        return obj
    
    result = test_function()
    output_str = output.getvalue()
    
    # The bug would cause this to fail because single tuple isn't handled correctly
    assert "CUSTOM[42]" in output_str


def test_custom_repr_multiple_tuples():
    """Test that custom_repr handles multiple custom repr functions"""
    
    class ClassA:
        def __init__(self, value):
            self.value = value
    
    class ClassB:
        def __init__(self, value):
            self.value = value
    
    def repr_a(obj):
        return f"A[{obj.value}]"
    
    def repr_b(obj):
        return f"B[{obj.value}]"
    
    custom_repr = ((ClassA, repr_a), (ClassB, repr_b))
    
    output = io.StringIO()
    
    @pysnooper.snoop(output=output, custom_repr=custom_repr)
    def test_function():
        obj_a = ClassA(1)
        obj_b = ClassB(2)
        return obj_a, obj_b
    
    result = test_function()
    output_str = output.getvalue()
    
    assert "A[1]" in output_str
    assert "B[2]" in output_str


def test_disabled_environment_variable():
    """Test that PYSNOOPER_DISABLED environment variable disables tracing"""
    
    # Set the environment variable
    os.environ['PYSNOOPER_DISABLED'] = '1'
    
    # Need to reload the module to pick up the environment variable
    if 'pysnooper.tracer' in sys.modules:
        del sys.modules['pysnooper.tracer']
    if 'pysnooper' in sys.modules:
        del sys.modules['pysnooper']
    
    import pysnooper
    
    output = io.StringIO()
    
    @pysnooper.snoop(output=output)
    def test_function():
        x = 42
        return x
    
    result = test_function()
    output_str = output.getvalue()
    
    # When disabled, no output should be generated
    assert output_str == ""
    assert result == 42
    
    # Clean up
    del os.environ['PYSNOOPER_DISABLED']


def test_utf8_encoding_in_file_writer():
    """Test that FileWriter uses UTF-8 encoding for non-ASCII characters"""
    
    import tempfile
    import os
    
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.log') as f:
        temp_file = f.name
    
    try:
        @pysnooper.snoop(output=temp_file)
        def test_function():
            # Use non-ASCII characters that would fail with ASCII encoding
            message = "Hello 世界"
            return message
        
        result = test_function()
        
        # Read the file back and verify UTF-8 content
        with open(temp_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        assert "世界" in content
        assert result == "Hello 世界"
        
    finally:
        if os.path.exists(temp_file):
            os.unlink(temp_file)


def test_source_encoding_detection():
    """Test that source encoding defaults to UTF-8 instead of ASCII"""
    
    # This test is harder to trigger directly, but we can test the behavior
    # by creating a scenario where the old ASCII default would fail
    
    output = io.StringIO()
    
    @pysnooper.snoop(output=output)
    def test_function():
        # Variable with non-ASCII name (if supported by Python version)
        var_with_unicode = "测试"
        return var_with_unicode
    
    result = test_function()
    output_str = output.getvalue()
    
    # Should not crash and should handle the Unicode content
    assert result == "测试"
    # The output should contain some trace information
    assert len(output_str) > 0