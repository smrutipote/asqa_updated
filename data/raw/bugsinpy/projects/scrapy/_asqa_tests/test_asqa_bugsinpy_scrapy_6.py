import pytest
from PIL import Image
import io
import tempfile
import os
from scrapy.pipelines.images import ImagesPipeline
from scrapy.http import Request
from scrapy.spiders import Spider
from scrapy.settings import Settings


def test_p_mode_image_conversion_transparency_handling():
    """Test that P mode images with transparency are properly converted to RGB with white background"""
    # Create a P mode image with transparency
    p_image = Image.new('P', (100, 100), color=0)
    # Add a palette with transparency
    palette = []
    for i in range(256):
        if i == 0:
            palette.extend([255, 0, 0])  # Red for transparent pixels
        else:
            palette.extend([0, 255, 0])  # Green for opaque pixels
    p_image.putpalette(palette)
    p_image.info['transparency'] = 0  # Make color 0 transparent
    
    # Fill part of the image with opaque pixels
    for x in range(50, 100):
        for y in range(50, 100):
            p_image.putpixel((x, y), 1)
    
    # Create pipeline with temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        settings = Settings({'IMAGES_STORE': temp_dir})
        pipeline = ImagesPipeline.from_settings(settings)
        
        # Convert image using the pipeline's convert_image method
        converted = pipeline.convert_image(p_image)
        
        # Check that transparent areas became white (255, 255, 255)
        # and opaque areas retained their color
        transparent_pixel = converted.getpixel((25, 25))  # Should be white
        opaque_pixel = converted.getpixel((75, 75))  # Should be green
        
        # This test will fail because the current implementation doesn't handle
        # transparency information properly when converting P mode images
        assert transparent_pixel == (255, 255, 255), f"Transparent pixel should be white, got {transparent_pixel}"
        assert opaque_pixel == (0, 255, 0), f"Opaque pixel should be green, got {opaque_pixel}"


def test_p_mode_image_without_transparency():
    """Test P mode image conversion without transparency"""
    # Create a P mode image without transparency
    p_image = Image.new('P', (50, 50))
    palette = []
    for i in range(256):
        palette.extend([i, 100, 200])  # Blue-ish palette
    p_image.putpalette(palette)
    
    # Fill with different palette indices
    for x in range(50):
        for y in range(50):
            p_image.putpixel((x, y), x % 256)
    
    with tempfile.TemporaryDirectory() as temp_dir:
        settings = Settings({'IMAGES_STORE': temp_dir})
        pipeline = ImagesPipeline.from_settings(settings)
        
        converted = pipeline.convert_image(p_image)
        
        # Verify it's RGB mode
        assert converted.mode == 'RGB'
        
        # Check that colors are preserved correctly
        original_rgba = p_image.convert('RGBA')
        expected_pixel = original_rgba.getpixel((10, 10))[:3]  # Take RGB only
        actual_pixel = converted.getpixel((10, 10))
        
        assert actual_pixel == expected_pixel, f"Color conversion failed: expected {expected_pixel}, got {actual_pixel}"


def test_p_mode_image_paste_mask_issue():
    """Test that reveals the mask parameter issue in paste operation"""
    # Create P mode image with alpha channel after RGBA conversion
    p_image = Image.new('P', (100, 100), color=0)
    palette = [255, 0, 0] * 256  # All red palette
    p_image.putpalette(palette)
    p_image.info['transparency'] = 0
    
    with tempfile.TemporaryDirectory() as temp_dir:
        settings = Settings({'IMAGES_STORE': temp_dir})
        pipeline = ImagesPipeline.from_settings(settings)
        
        # The bug: when pasting RGBA image onto RGBA background,
        # the second parameter should be a mask, not the image itself
        rgba_converted = p_image.convert("RGBA")
        background = Image.new('RGBA', rgba_converted.size, (255, 255, 255))
        
        # This will cause incorrect blending because image is used as both
        # source and mask in background.paste(image, image)
        try:
            background.paste(rgba_converted, rgba_converted)
            result = background.convert('RGB')
            
            # The paste operation with image as mask will produce unexpected results
            # Check if the result is what we expect (it won't be)
            pixel = result.getpixel((50, 50))
            
            # This assertion will fail, exposing the bug
            assert pixel == (255, 255, 255), f"Expected white background, got {pixel}"
            
        except Exception as e:
            # The paste operation might fail entirely with certain image configurations
            pytest.fail(f"Image paste operation failed: {e}")