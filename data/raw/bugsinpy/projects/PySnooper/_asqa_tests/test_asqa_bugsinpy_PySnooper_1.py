import pytest
import sys
import tempfile
import os
from io import StringIO
import pysnooper
from pysnooper.tracer import FileWriter, get_source_from_frame
from pysnooper import pycompat


def test_file_writer_unicode_handling():
    """Test that FileWriter properly handles unicode characters"""
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
        temp_path = f.name
    
    try:
        writer = FileWriter(temp_path, overwrite=True)
        unicode_text = "Hello 世界 🌍 café"
        writer.write(unicode_text)
        
        # Read back the file and verify unicode was preserved
        with open(temp_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        assert content == unicode_text
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def test_get_source_from_frame_utf8_encoding():
    """Test that get_source_from_frame uses utf-8 encoding instead of ascii"""
    # Create a frame with unicode content
    def test_function():
        # This comment contains unicode: café 世界
        x = "unicode string: café"
        return x
    
    frame = None
    def trace_calls(frame_obj, event, arg):
        nonlocal frame
        if event == 'call' and frame_obj.f_code.co_name == 'test_function':
            frame = frame_obj
        return trace_calls
    
    sys.settrace(trace_calls)
    try:
        test_function()
    finally:
        sys.settrace(None)
    
    if frame:
        # This should not raise UnicodeDecodeError with utf-8 encoding
        source_lines = get_source_from_frame(frame)
        assert isinstance(source_lines, list)
        assert len(source_lines) > 0


def test_pycompat_py2_flag():
    """Test that PY2 flag is correctly set"""
    if sys.version_info[0] == 3:
        assert pycompat.PY2 == False
        assert pycompat.PY3 == True
    else:
        assert pycompat.PY2 == True
        assert pycompat.PY3 == False


def test_snooper_with_unicode_output():
    """Test that pysnooper can handle unicode in traced code"""
    output = StringIO()
    
    @pysnooper.snoop(output=output)
    def unicode_function():
        message = "Hello 世界"
        café = "café"
        return message + " " + café
    
    result = unicode_function()
    output_content = output.getvalue()
    
    # The function should execute without encoding errors
    assert result == "Hello 世界 café"
    # Output should contain the traced execution
    assert len(output_content) > 0
    assert "unicode_function" in output_content


def test_file_writer_append_mode_unicode():
    """Test FileWriter append mode with unicode content"""
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
        temp_path = f.name
    
    try:
        writer = FileWriter(temp_path, overwrite=True)
        
        # Write initial unicode content
        writer.write("First line: café\n")
        
        # Write more unicode content (should append)
        writer.write("Second line: 世界\n")
        
        # Read back and verify both lines are present
        with open(temp_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        expected = "First line: café\nSecond line: 世界\n"
        assert content == expected
        
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)