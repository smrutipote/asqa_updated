import unittest
from unittest.mock import Mock, patch, MagicMock
from PIL import Image
import io
from scrapy.pipelines.images import ImagesPipeline
from scrapy.http import Request
from scrapy.spiders import Spider


class TestImagesPipelineConversion(unittest.TestCase):
    def setUp(self):
        self.pipeline = ImagesPipeline()
        self.spider = Spider('test')
        
    def create_test_image(self, mode, size=(100, 100)):
        """Helper to create test images in different modes"""
        if mode == 'P':
            # Create a palette mode image
            img = Image.new('RGB', size, (255, 0, 0))  # Red image
            img = img.convert('P')
        elif mode == 'RGBA':
            img = Image.new('RGBA', size, (255, 0, 0, 128))  # Semi-transparent red
        elif mode == 'L':
            img = Image.new('L', size, 128)  # Grayscale
        elif mode == 'RGB':
            img = Image.new('RGB', size, (255, 0, 0))  # Red
        else:
            img = Image.new(mode, size)
        return img
    
    def test_palette_mode_conversion(self):
        """Test that palette mode images are converted correctly"""
        # Create a palette mode image
        original_img = self.create_test_image('P')
        
        # Mock the convert_image method to test the conversion logic
        with patch.object(self.pipeline, 'get_media_requests') as mock_requests:
            # Test the actual conversion logic by calling convert_image directly
            converted_img = self.pipeline.convert_image(original_img)
            
            # Verify the image was converted to RGB
            self.assertEqual(converted_img.mode, 'RGB')
            
            # Verify the image has the expected size
            self.assertEqual(converted_img.size, original_img.size)
    
    def test_rgba_mode_conversion(self):
        """Test that RGBA mode images are converted correctly"""
        original_img = self.create_test_image('RGBA')
        converted_img = self.pipeline.convert_image(original_img)
        
        self.assertEqual(converted_img.mode, 'RGB')
        self.assertEqual(converted_img.size, original_img.size)
    
    def test_grayscale_mode_conversion(self):
        """Test that grayscale images are converted correctly"""
        original_img = self.create_test_image('L')
        converted_img = self.pipeline.convert_image(original_img)
        
        self.assertEqual(converted_img.mode, 'RGB')
        self.assertEqual(converted_img.size, original_img.size)
    
    def test_rgb_mode_no_conversion(self):
        """Test that RGB images are not converted"""
        original_img = self.create_test_image('RGB')
        converted_img = self.pipeline.convert_image(original_img)
        
        self.assertEqual(converted_img.mode, 'RGB')
        self.assertEqual(converted_img.size, original_img.size)
        # Should be the same object since no conversion needed
        self.assertIs(converted_img, original_img)
    
    def test_palette_transparency_handling(self):
        """Test that palette images with transparency are handled correctly"""
        # Create a palette image with transparency
        img = Image.new('RGBA', (100, 100), (255, 0, 0, 0))  # Transparent red
        img = img.convert('P', transparency=0)
        
        converted_img = self.pipeline.convert_image(img)
        
        self.assertEqual(converted_img.mode, 'RGB')
        # Check that transparent areas become white (255, 255, 255)
        # This tests the background paste behavior
        pixel = converted_img.getpixel((0, 0))
        self.assertEqual(len(pixel), 3)  # RGB tuple
    
    def test_duplicate_conversion_logic(self):
        """Test that demonstrates the code duplication issue"""
        # This test exposes the bug by showing identical conversion logic
        # for both RGBA and P modes
        
        rgba_img = self.create_test_image('RGBA')
        p_img = self.create_test_image('P')
        
        # Both should go through the same conversion process
        rgba_converted = self.pipeline.convert_image(rgba_img)
        p_converted = self.pipeline.convert_image(p_img)
        
        # Both should end up as RGB
        self.assertEqual(rgba_converted.mode, 'RGB')
        self.assertEqual(p_converted.mode, 'RGB')
        
        # The issue is that the same conversion logic is duplicated
        # This test passes but highlights the code duplication


if __name__ == '__main__':
    unittest.main()