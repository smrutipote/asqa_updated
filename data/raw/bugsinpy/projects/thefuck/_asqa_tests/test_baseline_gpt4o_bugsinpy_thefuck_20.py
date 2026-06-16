import pytest
from types import SimpleNamespace
from thefuck.rules import dirty_unzip

class DummyCommand:
    def __init__(self, script):
        self.script = script
        self.split_script = script.split()


def test__zip_file_finds_zip_file():
    cmd = DummyCommand('unzip -o archive.zip')
    assert dirty_unzip._zip_file(cmd) == 'archive.zip'


def test__zip_file_ignores_flags():
    cmd = DummyCommand('unzip -o -q archive.zip')
    assert dirty_unzip._zip_file(cmd) == 'archive.zip'


def test__zip_file_ignores_non_zip_files():
    cmd = DummyCommand('unzip -o file.txt archive.zip')
    assert dirty_unzip._zip_file(cmd) == 'archive.zip'


def test_match_returns_true_for_unzip_with_zip():
    cmd = DummyCommand('unzip archive.zip')
    assert dirty_unzip.match(cmd) is True


def test_match_returns_false_for_non_unzip():
    cmd = DummyCommand('ls -l')
    assert dirty_unzip.match(cmd) is False


def test_get_new_command_quotes_directory(monkeypatch):
    # monkeypatch quote to add quotes around directory
    monkeypatch.setattr(dirty_unzip, 'quote', lambda s: f'"{s}"')
    cmd = DummyCommand('unzip archive.zip')
    expected = 'unzip archive.zip -d "archive"'
    assert dirty_unzip.get_new_command(cmd) == expected


def test_get_new_command_handles_complex_script(monkeypatch):
    # Test that split_script is used and directory is quoted
    monkeypatch.setattr(dirty_unzip, 'quote', lambda s: f'"{s}"')
    cmd = DummyCommand('unzip -o archive.zip')
    expected = 'unzip -o archive.zip -d "archive"'
    assert dirty_unzip.get_new_command(cmd) == expected


def test_get_new_command_removes_zip_extension(monkeypatch):
    monkeypatch.setattr(dirty_unzip, 'quote', lambda s: s)
    cmd = DummyCommand('unzip archive.zip')
    new_cmd = dirty_unzip.get_new_command(cmd)
    assert new_cmd.endswith(' -d archive')


if __name__ == '__main__':
    pytest.main([__file__])