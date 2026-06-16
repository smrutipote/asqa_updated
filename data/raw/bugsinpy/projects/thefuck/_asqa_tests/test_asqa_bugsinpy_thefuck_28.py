import pytest
import os
from unittest.mock import Mock, patch
from thefuck.rules import fix_file


def test_fish_pattern_escaping():
    """Test that fish shell error pattern correctly handles parentheses"""
    command = Mock()
    command.stderr = "test.py (line 42): syntax error"
    command.stdout = ""
    
    # This should match with the corrected pattern
    result = fix_file.match(command, {})
    assert result is not None


def test_pattern_order_precedence():
    """Test that pattern order matters - first match should be used"""
    command = Mock()
    # This matches both the cargo pattern and the ghc pattern
    command.stderr = "main.rs:10:5: error: expected `;`"
    command.stdout = ""
    
    match_result = fix_file._search(command.stderr)
    assert match_result is not None
    # Should match cargo pattern (with col) not ghc pattern (without col)
    assert 'col' in match_result.groupdict()
    assert match_result.group('col') == '5'


@patch.dict(os.environ, {'EDITOR': 'vim'})
def test_get_new_command_with_column_support():
    """Test that column information is used when fixcolcmd is configured"""
    command = Mock()
    command.stderr = "main.rs:10:5: error: expected `;`"
    command.stdout = ""
    command.script = "cargo build"
    
    settings = Mock()
    settings.fixcolcmd = '{editor} {file} +{line}:{col}'
    settings.fixlinecmd = '{editor} {file} +{line}'
    
    result = fix_file.get_new_command(command, settings)
    assert "vim main.rs +10:5" in result


@patch.dict(os.environ, {'EDITOR': 'nano'})
def test_get_new_command_without_column_support():
    """Test that line-only format is used when fixcolcmd is None"""
    command = Mock()
    command.stderr = "test.py:25: syntax error"
    command.stdout = ""
    command.script = "python test.py"
    
    settings = Mock()
    settings.fixcolcmd = None
    settings.fixlinecmd = '{editor} {file} +{line}'
    
    result = fix_file.get_new_command(command, settings)
    assert "nano test.py +25" in result


@patch.dict(os.environ, {'EDITOR': 'code'})
def test_get_new_command_fallback_to_line_when_no_column():
    """Test fallback to line format when pattern has no column group"""
    command = Mock()
    command.stderr = "script.sh:15: command not found"
    command.stdout = ""
    command.script = "bash script.sh"
    
    settings = Mock()
    settings.fixcolcmd = '{editor} {file}:{line}:{col}'
    settings.fixlinecmd = '{editor} {file}:{line}'
    
    result = fix_file.get_new_command(command, settings)
    # Should use fixlinecmd since no column in match
    assert "code script.sh:15" in result


def test_fish_pattern_without_escaping_fails():
    """Test that unescaped parentheses in fish pattern would fail to match"""
    # Simulate the old pattern without escaping
    old_pattern = r'^{file} \(line {line}\):'
    test_string = "test.py (line 42): syntax error"
    
    # This should demonstrate the bug - unescaped parens don't match literal parens
    import re
    pattern = old_pattern.format(file=r'(?P<file>[^:\s]+)', line=r'(?P<line>\d+)')
    match = re.search(pattern, test_string)
    assert match is None  # This exposes the bug in the original code