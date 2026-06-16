import unittest
from scrapy.http.response import Response
from scrapy.http import Request
from scrapy.link import Link

class DummyResponse(Response):
    def __init__(self, url):
        self._url = url
    @property
    def url(self):
        return self._url
    def urljoin(self, url):
        # Simplified urljoin for testing
        if url.startswith('http'):
            return url
        return self.url + url

class ResponseTest(unittest.TestCase):
    def setUp(self):
        self.response = DummyResponse('http://example.com')

    def test_request_with_none_url_raises(self):
        with self.assertRaises(ValueError) as cm:
            self.response.request(url=None)
        self.assertEqual(str(cm.exception), "url can't be None")

    def test_request_with_link(self):
        link = Link(url='http://test.com')
        req = self.response.request(url=link)
        self.assertIsInstance(req, Request)
        self.assertEqual(req.url, 'http://test.com')

    def test_request_with_relative_url(self):
        req = self.response.request(url='/path')
        self.assertIsInstance(req, Request)
        self.assertEqual(req.url, 'http://example.com/path')

if __name__ == '__main__':
    unittest.main()
