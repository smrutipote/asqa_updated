import pytest
from scrapy.http import Response, Request
from scrapy.link import Link
from scrapy.http.response import HtmlResponse


class TestResponseFollow:
    def test_follow_with_none_url_raises_valueerror(self):
        """Test that follow() raises ValueError when url is None"""
        response = Response(url="http://example.com")
        
        with pytest.raises(ValueError, match="url can't be None"):
            response.follow(None)
    
    def test_follow_with_valid_url_string(self):
        """Test that follow() works with valid URL string"""
        response = Response(url="http://example.com")
        request = response.follow("/path")
        
        assert isinstance(request, Request)
        assert request.url == "http://example.com/path"
    
    def test_follow_with_link_object(self):
        """Test that follow() works with Link object"""
        response = Response(url="http://example.com")
        link = Link(url="/path")
        request = response.follow(link)
        
        assert isinstance(request, Request)
        assert request.url == "http://example.com/path"
    
    def test_follow_with_empty_string_url(self):
        """Test that follow() works with empty string URL"""
        response = Response(url="http://example.com")
        request = response.follow("")
        
        assert isinstance(request, Request)
        assert request.url == "http://example.com"
    
    def test_follow_with_callback(self):
        """Test that follow() passes callback correctly"""
        response = Response(url="http://example.com")
        
        def dummy_callback(response):
            pass
        
        request = response.follow("/path", callback=dummy_callback)
        
        assert isinstance(request, Request)
        assert request.callback == dummy_callback
    
    def test_follow_with_method(self):
        """Test that follow() passes method correctly"""
        response = Response(url="http://example.com")
        request = response.follow("/path", method="POST")
        
        assert isinstance(request, Request)
        assert request.method == "POST"
    
    def test_follow_preserves_original_behavior_for_valid_inputs(self):
        """Test that the change doesn't break existing functionality"""
        response = Response(url="http://example.com/page")
        
        # Test relative URL
        request1 = response.follow("../other")
        assert request1.url == "http://example.com/other"
        
        # Test absolute URL
        request2 = response.follow("http://other.com/path")
        assert request2.url == "http://other.com/path"
        
        # Test fragment URL
        request3 = response.follow("#section")
        assert request3.url == "http://example.com/page#section"