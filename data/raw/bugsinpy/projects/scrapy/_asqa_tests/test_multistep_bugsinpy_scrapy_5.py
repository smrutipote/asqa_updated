import pytest
from scrapy.http.response import Response
from scrapy.http import Request

def test_follow_raises_value_error_on_none_url():
    response = Response(url='http://example.com')
    with pytest.raises(TypeError) as excinfo:
        response.follow(None)
    assert "url must be str or scrapy.http.Request" in str(excinfo.value) or "None" in str(excinfo.value)