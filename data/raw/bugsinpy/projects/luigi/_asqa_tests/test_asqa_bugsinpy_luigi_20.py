import luigi
import pytest


class TestTaskParamsStr:
    
    def test_params_str_includes_insignificant_params(self):
        """Test that params_str now includes parameters marked as not significant"""
        
        class TestParam(luigi.Parameter):
            def __init__(self, *args, **kwargs):
                self.significant = kwargs.pop('significant', True)
                super(TestParam, self).__init__(*args, **kwargs)
        
        class TestTask(luigi.Task):
            significant_param = TestParam(default="sig_value", significant=True)
            insignificant_param = TestParam(default="insig_value", significant=False)
        
        task = TestTask()
        params_str = task.params_str()
        
        # Before the change, insignificant params would be excluded
        # After the change, they should be included
        assert "significant_param" in params_str
        assert "insignificant_param" in params_str
        assert params_str["significant_param"] == "sig_value"
        assert params_str["insignificant_param"] == "insig_value"
    
    def test_params_str_with_multiple_insignificant_params(self):
        """Test multiple insignificant parameters are all included"""
        
        class TestParam(luigi.Parameter):
            def __init__(self, *args, **kwargs):
                self.significant = kwargs.pop('significant', True)
                super(TestParam, self).__init__(*args, **kwargs)
        
        class TestTask(luigi.Task):
            param1 = TestParam(default="value1", significant=False)
            param2 = TestParam(default="value2", significant=False)
            param3 = TestParam(default="value3", significant=True)
        
        task = TestTask()
        params_str = task.params_str()
        
        # All parameters should now be included regardless of significance
        assert len(params_str) == 3
        assert "param1" in params_str
        assert "param2" in params_str
        assert "param3" in params_str
    
    def test_params_str_with_custom_values(self):
        """Test that insignificant params with custom values are included"""
        
        class TestParam(luigi.Parameter):
            def __init__(self, *args, **kwargs):
                self.significant = kwargs.pop('significant', True)
                super(TestParam, self).__init__(*args, **kwargs)
        
        class TestTask(luigi.Task):
            insignificant_param = TestParam(significant=False)
        
        task = TestTask(insignificant_param="custom_value")
        params_str = task.params_str()
        
        # The insignificant parameter with custom value should be included
        assert "insignificant_param" in params_str
        assert params_str["insignificant_param"] == "custom_value"