import pytest
import sys
import os

# Add the scrapy source to Python path
sys.path.insert(0, '/tmp/scrapy')

from scrapy.http import Response, Request
from scrapy.link import Link


def test_follow_with_none_url_raises_valueerror():
    """Test that follow() raises ValueError when url is None"""
    response = Response("http://example.com")
    
    with pytest.raises(ValueError, match="url can't be None"):
        response.follow(None)


def test_follow_with_none_url_and_callback():
    """Test that follow() raises ValueError when url is None even with callback"""
    response = Response("http://example.com")
    
    def dummy_callback(response):
        pass
    
    with pytest.raises(ValueError, match="url can't be None"):
        response.follow(None, callback=dummy_callback)


def test_follow_with_none_url_and_method():
    """Test that follow() raises ValueError when url is None with method parameter"""
    response = Response("http://example.com")
    
    with pytest.raises(ValueError, match="url can't be None"):
        response.follow(None, method='POST')


def test_follow_with_valid_string_url_works():
    """Test that follow() works normally with valid string URL"""
    response = Response("http://example.com")
    request = response.follow("/path")
    
    assert isinstance(request, Request)
    assert request.url == "http://example.com/path"


def test_follow_with_link_object_works():
    """Test that follow() works normally with Link object"""
    response = Response("http://example.com")
    link = Link(url="/path")
    request = response.follow(link)
    
    assert isinstance(request, Request)
    assert request.url == "http://example.com/path"


def test_follow_with_empty_string_url_works():
    """Test that follow() works with empty string (not None)"""
    response = Response("http://example.com")
    request = response.follow("")
    
    assert isinstance(request, Request)
    assert request.url == "http://example.com"