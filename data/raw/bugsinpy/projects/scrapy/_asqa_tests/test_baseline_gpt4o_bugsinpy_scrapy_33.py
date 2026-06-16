import logging
import unittest
from unittest.mock import MagicMock, patch
from twisted.python.failure import Failure
from scrapy.utils.log import failure_to_exc_info

class DummyFailure:
    def __init__(self):
        self.type = ValueError
        self.value = ValueError('test error')
        self.tb = None

class TestLoggingWithFailure(unittest.TestCase):
    def setUp(self):
        self.logger = logging.getLogger('scrapy.test')
        self.logger.setLevel(logging.DEBUG)
        self.log_records = []

        class ListHandler(logging.Handler):
            def emit(inner_self, record):
                self.log_records.append(record)

        self.handler = ListHandler()
        self.logger.addHandler(self.handler)

    def tearDown(self):
        self.logger.removeHandler(self.handler)

    def test_failure_to_exc_info_returns_tuple_for_failure(self):
        failure = Failure(ValueError('error'))
        exc_info = failure_to_exc_info(failure)
        self.assertIsInstance(exc_info, tuple)
        self.assertEqual(exc_info[0], ValueError)

    def test_failure_to_exc_info_returns_none_for_non_failure(self):
        exc_info = failure_to_exc_info(Exception('not a failure'))
        self.assertIsNone(exc_info)

    def test_logger_error_with_failure_in_exc_info(self):
        failure = Failure(ValueError('error'))
        with patch('scrapy.utils.log.failure_to_exc_info', wraps=failure_to_exc_info) as mock_func:
            self.logger.error('Test error log', exc_info=failure_to_exc_info(failure), extra={'spider': 'testspider'})
            mock_func.assert_called_once_with(failure)
        self.assertTrue(any('Test error log' in record.getMessage() for record in self.log_records))

    def test_logger_info_with_failure_in_exc_info(self):
        failure = Failure(ValueError('error'))
        with patch('scrapy.utils.log.failure_to_exc_info', wraps=failure_to_exc_info) as mock_func:
            self.logger.info('Test info log', exc_info=failure_to_exc_info(failure), extra={'spider': 'testspider'})
            mock_func.assert_called_once_with(failure)
        self.assertTrue(any('Test info log' in record.getMessage() for record in self.log_records))

if __name__ == '__main__':
    unittest.main()
