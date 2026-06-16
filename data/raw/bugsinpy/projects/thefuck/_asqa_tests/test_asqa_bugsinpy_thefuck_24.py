import pytest
from thefuck.types import CorrectedCommand, SortedCorrectedCommandsSequence, Command


def test_corrected_command_equality_ignores_priority():
    cmd1 = CorrectedCommand("ls -la", None, 1)
    cmd2 = CorrectedCommand("ls -la", None, 5)
    assert cmd1 == cmd2


def test_corrected_command_equality_considers_script_and_side_effect():
    cmd1 = CorrectedCommand("ls -la", None, 1)
    cmd2 = CorrectedCommand("ls -lb", None, 1)
    assert cmd1 != cmd2
    
    cmd3 = CorrectedCommand("ls -la", lambda: None, 1)
    cmd4 = CorrectedCommand("ls -la", None, 1)
    assert cmd3 != cmd4


def test_corrected_command_hash_consistency():
    cmd1 = CorrectedCommand("ls -la", None, 1)
    cmd2 = CorrectedCommand("ls -la", None, 5)
    assert hash(cmd1) == hash(cmd2)


def test_sorted_corrected_commands_sequence_remove_duplicates_bug():
    # Create a mock command for _cached[0]
    cached_cmd = CorrectedCommand("git status", None, 10)
    
    # Create test commands with different priorities but same script/side_effect
    cmd1 = CorrectedCommand("ls -la", None, 1)
    cmd2 = CorrectedCommand("ls -la", None, 5)
    cmd3 = CorrectedCommand("ls -lb", None, 3)
    
    sequence = SortedCorrectedCommandsSequence()
    sequence._cached = [cached_cmd]
    
    # This should remove duplicates but the bug in _remove_duplicates causes issues
    # The bug is in the line: if command.script != self._cached[0]
    # It should be: if command.script != self._cached[0].script
    result = sequence._remove_duplicates([cmd1, cmd2, cmd3])
    
    # This will fail because the comparison is wrong - comparing CorrectedCommand object to string
    # The bug causes a TypeError or incorrect filtering
    assert len(result) == 2  # Should have cmd2 (higher priority) and cmd3


def test_sorted_corrected_commands_sequence_get_corrected_commands():
    cmd1 = CorrectedCommand("ls -la", None, 1)
    cmd2 = CorrectedCommand("ls -la", None, 5)  # Same script/side_effect, higher priority
    cmd3 = CorrectedCommand("ls -lb", None, 3)
    
    sequence = SortedCorrectedCommandsSequence()
    sequence._commands = [cmd1, cmd2, cmd3]
    
    # This should return only the first two different commands
    result = sequence.get_corrected_commands()
    
    # The bug in _remove_duplicates will cause this to fail
    assert len(result) <= 2


def test_corrected_command_set_operations():
    # Test that CorrectedCommand objects work correctly in sets
    cmd1 = CorrectedCommand("ls -la", None, 1)
    cmd2 = CorrectedCommand("ls -la", None, 5)
    cmd3 = CorrectedCommand("ls -lb", None, 3)
    
    command_set = {cmd1, cmd2, cmd3}
    
    # Should only have 2 unique commands since cmd1 and cmd2 are equal
    assert len(command_set) == 2