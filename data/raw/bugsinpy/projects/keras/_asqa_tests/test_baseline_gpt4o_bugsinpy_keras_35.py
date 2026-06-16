import numpy as np
import pytest
from keras.preprocessing.image import ImageDataGenerator, DirectoryIterator, NumpyArrayIterator
from PIL import Image
import os
import tempfile

# Dummy preprocessing function that converts input to float and adds 1
# Works for both numpy arrays and PIL Images

def dummy_preprocessing_function(x):
    if isinstance(x, np.ndarray):
        return x.astype('float32') + 1
    elif isinstance(x, Image.Image):
        # Convert to numpy array, add 1, then back to Image
        arr = np.array(x).astype('float32') + 1
        arr = np.clip(arr, 0, 255).astype('uint8')
        return Image.fromarray(arr)
    else:
        return x


def test_numpy_array_iterator_applies_preprocessing_function():
    x = np.random.randint(0, 255, (10, 5, 5, 3), dtype='uint8')
    datagen = ImageDataGenerator(preprocessing_function=dummy_preprocessing_function)
    iterator = NumpyArrayIterator(x, y=np.zeros((10,)), image_data_generator=datagen, batch_size=2)
    batch_x, _ = next(iterator)
    # The preprocessing function adds 1, so min value should be >= 1
    assert batch_x.min() >= 1


def test_directory_iterator_applies_preprocessing_function_and_resizes():
    # Create temporary directory with one image
    with tempfile.TemporaryDirectory() as tmpdir:
        img = Image.new('RGB', (10, 10), color='red')
        img_path = os.path.join(tmpdir, 'test.jpg')
        img.save(img_path)

        datagen = ImageDataGenerator(preprocessing_function=dummy_preprocessing_function)
        # target_size different from original to test resizing
        iterator = DirectoryIterator(tmpdir, datagen, target_size=(5, 5), batch_size=1)
        batch_x, _ = next(iterator)
        # Check shape is resized
        assert batch_x.shape[1:3] == (5, 5)
        # Check preprocessing function applied: min pixel value >= 1
        assert batch_x.min() >= 1


def test_directory_iterator_invalid_interpolation():
    with tempfile.TemporaryDirectory() as tmpdir:
        img = Image.new('RGB', (10, 10), color='red')
        img_path = os.path.join(tmpdir, 'test.jpg')
        img.save(img_path)

        datagen = ImageDataGenerator(preprocessing_function=None)
        # Use invalid interpolation string
        with pytest.raises(ValueError):
            DirectoryIterator(tmpdir, datagen, target_size=(5, 5), batch_size=1, interpolation='invalid')


if __name__ == '__main__':
    test_numpy_array_iterator_applies_preprocessing_function()
    test_directory_iterator_applies_preprocessing_function_and_resizes()
    test_directory_iterator_invalid_interpolation()
    print('All tests passed.')
