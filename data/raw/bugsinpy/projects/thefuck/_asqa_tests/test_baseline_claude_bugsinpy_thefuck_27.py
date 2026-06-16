import pytest
from thefuck.rules.open import match, get_new_command
from thefuck.types import Command


class TestOpenRule:
    def test_match_valid_open_command(self):
        """Test that match correctly identifies valid open commands."""
        command = Command('open google.com', '')
        assert match(command, {}) is True
        
        command = Command('open example.org', '')
        assert match(command, {}) is True
        
        command = Command('open subdomain.example.com', '')
        assert match(command, {}) is True

    def test_match_invalid_commands(self):
        """Test that match rejects invalid commands."""
        command = Command('curl google.com', '')
        assert match(command, {}) is False
        
        command = Command('wget example.com', '')
        assert match(command, {}) is False
        
        command = Command('open', '')
        assert match(command, {}) is False
        
        command = Command('open http://google.com', '')
        assert match(command, {}) is False

    def test_get_new_command_simple_domain(self):
        """Test get_new_command with simple domain."""
        command = Command('open google.com', '')
        result = get_new_command(command, {})
        assert result == 'open http://google.com'

    def test_get_new_command_with_path(self):
        """Test get_new_command with domain and path."""
        command = Command('open example.com/path/to/page', '')
        result = get_new_command(command, {})
        assert result == 'open http://example.com/path/to/page'

    def test_get_new_command_multiple_open_occurrences(self):
        """Test get_new_command when 'open' appears multiple times - this exposes the bug."""
        command = Command('open openai.com', '')
        result = get_new_command(command, {})
        # The new implementation would incorrectly produce: 'http://openai.com'
        # The old implementation would correctly produce: 'open http://openai.com'
        assert result == 'open http://openai.com'
        
    def test_get_new_command_open_in_domain_name(self):
        """Test get_new_command when domain contains 'open'."""
        command = Command('open opensource.org', '')
        result = get_new_command(command, {})
        # Bug: new implementation produces 'http://ensource.org'
        # Correct: should produce 'open http://opensource.org'
        assert result == 'open http://opensource.org'
        
    def test_get_new_command_open_substring_in_url(self):
        """Test get_new_command when URL contains 'open' as substring."""
        command = Command('open example.com/open/page', '')
        result = get_new_command(command, {})
        # Bug: new implementation produces 'http://example.com/http://page'
        # Correct: should produce 'open http://example.com/open/page'
        assert result == 'open http://example.com/open/page'

    def test_get_new_command_edge_cases(self):
        """Test edge cases for get_new_command."""
        # Test with subdomain
        command = Command('open sub.example.com', '')
        result = get_new_command(command, {})
        assert result == 'open http://sub.example.com'
        
        # Test with port
        command = Command('open localhost:8080', '')
        result = get_new_command(command, {})
        assert result == 'open http://localhost:8080'
        
        # Test with query parameters
        command = Command('open example.com?param=value', '')
        result = get_new_command(command, {})
        assert result == 'open http://example.com?param=value'