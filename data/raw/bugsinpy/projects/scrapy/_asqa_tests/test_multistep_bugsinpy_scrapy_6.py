import io
import unittest
from PIL import Image
from scrapy.pipelines import images


class TestImagesPipelineImageToJpeg(unittest.TestCase):
    def setUp(self):
        self.pipeline = images.ImagesPipeline(store_uri='')

    def _image_to_bytes(self, image, format='PNG'):
        buf = io.BytesIO()
        image.save(buf, format=format)
        buf.seek(0)
        return buf.read()

    def test_image_to_jpeg_with_p_mode_palette(self):
        # Create a palette-based image (mode 'P')
        palette_image = Image.new('P', (10, 10))
        # Create a simple palette: red, green, blue, black
        palette = []
        palette.extend([255, 0, 0])  # red
        palette.extend([0, 255, 0])  # green
        palette.extend([0, 0, 255])  # blue
        palette.extend([0, 0, 0])    # black
        # Fill the rest of the palette with zeros
        palette.extend([0, 0, 0] * (256 - 4))
        palette_image.putpalette(palette)

        # Fill image with palette index 1 (green)
        for x in range(10):
            for y in range(10):
                palette_image.putpixel((x, y), 1)

        # Convert to jpeg using the pipeline method
        jpeg_bytes = self.pipeline.image_to_jpeg(palette_image)

        # Load the jpeg bytes back to an image
        jpeg_image = Image.open(io.BytesIO(jpeg_bytes))

        # Assert the output image is RGB mode
        self.assertEqual(jpeg_image.mode, 'RGB')

        # Assert the size is preserved
        self.assertEqual(jpeg_image.size, palette_image.size)

        # Check that the color is approximately green (0,255,0)
        # JPEG compression may alter colors slightly, so allow some tolerance
        r, g, b = jpeg_image.getpixel((5, 5))
        self.assertTrue(abs(r - 0) < 30)
        self.assertTrue(abs(g - 255) < 30)
        self.assertTrue(abs(b - 0) < 30)

    def test_image_to_jpeg_with_p_mode_transparency(self):
        # Create a palette-based image with transparency
        palette_image = Image.new('P', (10, 10))
        # Palette with red, green, blue, black
        palette = []
        palette.extend([255, 0, 0])  # red
        palette.extend([0, 255, 0])  # green
        palette.extend([0, 0, 255])  # blue
        palette.extend([0, 0, 0])    # black
        palette.extend([0, 0, 0] * (256 - 4))
        palette_image.putpalette(palette)

        # Set transparency index to 0 (red)
        palette_image.info['transparency'] = 0

        # Fill image with palette index 0 (red, transparent)
        for x in range(10):
            for y in range(10):
                palette_image.putpixel((x, y), 0)

        # Convert to jpeg using the pipeline method
        jpeg_bytes = self.pipeline.image_to_jpeg(palette_image)

        # Load the jpeg bytes back to an image
        jpeg_image = Image.open(io.BytesIO(jpeg_bytes))

        # Assert the output image is RGB mode
        self.assertEqual(jpeg_image.mode, 'RGB')

        # Assert the size is preserved
        self.assertEqual(jpeg_image.size, palette_image.size)

        # Since transparency is lost and background is white,
        # the color should be white (255,255,255)
        r, g, b = jpeg_image.getpixel((5, 5))
        self.assertTrue(abs(r - 255) < 10)
        self.assertTrue(abs(g - 255) < 10)
        self.assertTrue(abs(b - 255) < 10)

    def test_image_to_jpeg_with_rgb_mode(self):
        # Create a simple RGB image
        rgb_image = Image.new('RGB', (10, 10), (123, 222, 111))

        jpeg_bytes = self.pipeline.image_to_jpeg(rgb_image)
        jpeg_image = Image.open(io.BytesIO(jpeg_bytes))

        self.assertEqual(jpeg_image.mode, 'RGB')
        self.assertEqual(jpeg_image.size, rgb_image.size)
        r, g, b = jpeg_image.getpixel((5, 5))
        self.assertTrue(abs(r - 123) < 10)
        self.assertTrue(abs(g - 222) < 10)
        self.assertTrue(abs(b - 111) < 10)

    def test_image_to_jpeg_with_rgba_mode(self):
        # Create an RGBA image with transparency
        rgba_image = Image.new('RGBA', (10, 10), (10, 20, 30, 128))

        jpeg_bytes = self.pipeline.image_to_jpeg(rgba_image)
        jpeg_image = Image.open(io.BytesIO(jpeg_bytes))

        self.assertEqual(jpeg_image.mode, 'RGB')
        self.assertEqual(jpeg_image.size, rgba_image.size)

        # The background is white, so the color should be blended with white
        r, g, b = jpeg_image.getpixel((5, 5))
        # The color should be between original color and white
        self.assertTrue(10 <= r <= 255)
        self.assertTrue(20 <= g <= 255)
        self.assertTrue(30 <= b <= 255)


if __name__ == '__main__':
    unittest.main()