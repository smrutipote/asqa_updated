import logging
import unittest
from twisted.python.failure import Failure
from scrapy.utils.log import failure_to_exc_info

class DummyException(Exception):
    pass

class TestFailureToExcInfo(unittest.TestCase):

    def test_failure_to_exc_info_with_failure_instance(self):
        try:
            raise DummyException("test error")
        except DummyException:
            failure = Failure()
        exc_info = failure_to_exc_info(failure)
        self.assertIsInstance(exc_info, tuple)
        self.assertEqual(exc_info[0], DummyException)
        self.assertIsInstance(exc_info[2], type(failure.tb))

    def test_failure_to_exc_info_with_non_failure(self):
        exc_info = failure_to_exc_info("not a failure")
        self.assertIsNone(exc_info)

class TestLoggingWithFailure(unittest.TestCase):

    def setUp(self):
        self.logger = logging.getLogger("testlogger")
        self.logger.setLevel(logging.DEBUG)
        self.log_output = []

        class ListHandler(logging.Handler):
            def emit(inner_self, record):
                self.log_output.append(record)

        self.handler = ListHandler()
        self.logger.addHandler(self.handler)

    def tearDown(self):
        self.logger.removeHandler(self.handler)

    def test_logger_error_with_failure(self):
        try:
            raise DummyException("error for logging")
        except DummyException:
            failure = Failure()
        # Use failure_to_exc_info to pass exc_info to logger.error
        self.logger.error("Logging error with failure", exc_info=failure_to_exc_info(failure), extra={'spider': 'dummy_spider'})

        self.assertTrue(any("Logging error with failure" in record.getMessage() for record in self.log_output))
        # Check that exc_info is set in the log record
        found = False
        for record in self.log_output:
            if record.getMessage() == "Logging error with failure":
                self.assertIsNotNone(record.exc_info)
                exc_type, exc_value, tb = record.exc_info
                self.assertEqual(exc_type, DummyException)
                self.assertEqual(str(exc_value), "error for logging")
                found = True
        self.assertTrue(found)

    def test_logger_info_with_failure(self):
        try:
            raise DummyException("info level error")
        except DummyException:
            failure = Failure()
        self.logger.info("Logging info with failure", exc_info=failure_to_exc_info(failure), extra={'spider': 'dummy_spider'})

        self.assertTrue(any("Logging info with failure" in record.getMessage() for record in self.log_output))
        found = False
        for record in self.log_output:
            if record.getMessage() == "Logging info with failure":
                self.assertIsNotNone(record.exc_info)
                exc_type, exc_value, tb = record.exc_info
                self.assertEqual(exc_type, DummyException)
                self.assertEqual(str(exc_value), "info level error")
                found = True
        self.assertTrue(found)

if __name__ == "__main__":
    unittest.main()