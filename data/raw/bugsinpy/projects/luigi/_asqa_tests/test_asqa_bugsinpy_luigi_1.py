import pytest
import tornado.web
import tornado.testing
from unittest.mock import Mock, MagicMock
from luigi.server import MetricsHandler


class TestMetricsHandler(tornado.testing.AsyncHTTPTestCase):
    
    def setUp(self):
        super().setUp()
        self.mock_scheduler = Mock()
        self.mock_state = Mock()
        self.mock_metrics_collector = Mock()
        self.mock_metrics = Mock()
        
        self.mock_scheduler._state = self.mock_state
        self.mock_state._metrics_collector = self.mock_metrics_collector
        self.mock_metrics_collector.generate_latest.return_value = self.mock_metrics
    
    def get_app(self):
        return tornado.web.Application([
            (r"/metrics", MetricsHandler, {"scheduler": self.mock_scheduler})
        ])
    
    def test_get_calls_configure_http_handler_on_metrics_collector_not_metrics(self):
        """Test that configure_http_handler is called on metrics_collector, not on metrics object"""
        # Setup: metrics_collector and metrics have different configure_http_handler behavior
        self.mock_metrics_collector.configure_http_handler = Mock()
        self.mock_metrics.configure_http_handler = Mock(side_effect=AttributeError("metrics object has no configure_http_handler"))
        
        # Create handler directly to test the get method
        handler = MetricsHandler(Mock(), Mock(), scheduler=self.mock_scheduler)
        handler.write = Mock()
        
        # Execute
        handler.get()
        
        # Verify that configure_http_handler was called on metrics_collector, not metrics
        self.mock_metrics_collector.configure_http_handler.assert_called_once_with(handler)
        self.mock_metrics.configure_http_handler.assert_not_called()
    
    def test_get_with_different_interfaces_between_collector_and_metrics(self):
        """Test behavior when metrics_collector and metrics have different interfaces"""
        # Setup: metrics object doesn't have configure_http_handler method
        self.mock_metrics_collector.configure_http_handler = Mock()
        delattr(self.mock_metrics, 'configure_http_handler')
        
        handler = MetricsHandler(Mock(), Mock(), scheduler=self.mock_scheduler)
        handler.write = Mock()
        
        # This should work with the new code (calling on metrics_collector)
        # but would fail with old code (calling on metrics)
        handler.get()
        
        # Verify correct behavior
        self.mock_metrics_collector.configure_http_handler.assert_called_once_with(handler)
        handler.write.assert_called_once_with(self.mock_metrics)
    
    def test_get_when_metrics_collector_configure_fails_but_metrics_configure_works(self):
        """Test case where metrics_collector.configure_http_handler fails but metrics.configure_http_handler would work"""
        # Setup: metrics_collector fails, but metrics would succeed
        self.mock_metrics_collector.configure_http_handler = Mock(side_effect=Exception("collector configure failed"))
        self.mock_metrics.configure_http_handler = Mock()  # This would work
        
        handler = MetricsHandler(Mock(), Mock(), scheduler=self.mock_scheduler)
        handler.write = Mock()
        
        # The new code should fail because it calls metrics_collector.configure_http_handler
        with pytest.raises(Exception, match="collector configure failed"):
            handler.get()
        
        # Verify that metrics.configure_http_handler was never called
        self.mock_metrics.configure_http_handler.assert_not_called()