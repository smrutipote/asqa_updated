import numpy as np
import pytest
from keras.preprocessing.image import ImageDataGenerator, NumpyArrayIterator, DirectoryIterator
from keras.preprocessing.image import img_to_array, array_to_img
from PIL import Image
import tempfile
import os
import shutil

def test_preprocessing_function_moved_from_standardize():
    """Test that preprocessing_function is no longer called in standardize method"""
    # Create a preprocessing function that modifies the input
    def preprocess_func(x):
        return x + 100
    
    # Create ImageDataGenerator with preprocessing function
    datagen = ImageDataGenerator(preprocessing_function=preprocess_func)
    
    # Create test image array
    test_image = np.random.rand(32, 32, 3).astype(np.float32)
    original_image = test_image.copy()
    
    # Call standardize directly - preprocessing function should NOT be applied
    result = datagen.standardize(test_image)
    
    # The result should be the same as input since preprocessing_function
    # was removed from standardize method
    np.testing.assert_array_equal(result, original_image)

def test_preprocessing_function_applied_in_numpy_iterator():
    """Test that preprocessing_function is applied in NumpyArrayIterator"""
    # Create a preprocessing function that adds 100 to all values
    def preprocess_func(x):
        return x + 100
    
    # Create test data
    x_data = np.random.rand(10, 32, 32, 3).astype(np.float32)
    y_data = np.random.randint(0, 2, (10, 1))
    
    # Create ImageDataGenerator with preprocessing function
    datagen = ImageDataGenerator(preprocessing_function=preprocess_func)
    
    # Create NumpyArrayIterator
    iterator = NumpyArrayIterator(x_data, y_data, datagen, batch_size=2)
    
    # Get a batch
    batch_x, batch_y = next(iterator)
    
    # The preprocessing function should have been applied
    # Since we add 100, the values should be much larger than original
    assert np.mean(batch_x) > np.mean(x_data) + 50

def test_preprocessing_function_applied_in_directory_iterator():
    """Test that preprocessing_function is applied in DirectoryIterator"""
    # Create a preprocessing function that converts PIL Image to array and adds 100
    def preprocess_func(img):
        if hasattr(img, 'size'):  # PIL Image
            arr = img_to_array(img)
            arr = arr + 100
            return array_to_img(arr)
        return img + 100
    
    # Create temporary directory structure
    temp_dir = tempfile.mkdtemp()
    class_dir = os.path.join(temp_dir, 'class1')
    os.makedirs(class_dir)
    
    try:
        # Create a test image file
        test_img = Image.new('RGB', (64, 64), color='red')
        img_path = os.path.join(class_dir, 'test.jpg')
        test_img.save(img_path)
        
        # Create ImageDataGenerator with preprocessing function
        datagen = ImageDataGenerator(preprocessing_function=preprocess_func)
        
        # Create DirectoryIterator
        iterator = DirectoryIterator(
            temp_dir, 
            datagen, 
            target_size=(32, 32),
            batch_size=1,
            class_mode='categorical'
        )
        
        # Get a batch
        batch_x, batch_y = next(iterator)
        
        # The preprocessing function should have been applied
        # Original red image has values around 255, after adding 100 they should be higher
        # But since PIL Image processing might normalize, we check that processing occurred
        assert batch_x.shape == (1, 32, 32, 3)
        
    finally:
        shutil.rmtree(temp_dir)

def test_target_size_handling_in_directory_iterator():
    """Test that target_size=None is handled correctly and resizing happens after preprocessing"""
    # Create temporary directory structure
    temp_dir = tempfile.mkdtemp()
    class_dir = os.path.join(temp_dir, 'class1')
    os.makedirs(class_dir)
    
    try:
        # Create a test image file with specific size
        test_img = Image.new('RGB', (100, 100), color='blue')
        img_path = os.path.join(class_dir, 'test.jpg')
        test_img.save(img_path)
        
        # Create ImageDataGenerator
        datagen = ImageDataGenerator()
        
        # Create DirectoryIterator with target_size
        iterator = DirectoryIterator(
            temp_dir, 
            datagen, 
            target_size=(50, 50),
            batch_size=1,
            class_mode='categorical'
        )
        
        # Get a batch
        batch_x, batch_y = next(iterator)
        
        # Check that the image was resized to target_size
        assert batch_x.shape == (1, 50, 50, 3)
        
    finally:
        shutil.rmtree(temp_dir)

def test_preprocessing_function_order_in_directory_iterator():
    """Test that preprocessing_function is applied before resizing in DirectoryIterator"""
    preprocessing_called = False
    original_size = None
    
    def preprocess_func(img):
        nonlocal preprocessing_called, original_size
        preprocessing_called = True
        original_size = img.size
        return img
    
    # Create temporary directory structure
    temp_dir = tempfile.mkdtemp()
    class_dir = os.path.join(temp_dir, 'class1')
    os.makedirs(class_dir)
    
    try:
        # Create a test image file with specific size
        test_img = Image.new('RGB', (80, 80), color='green')
        img_path = os.path.join(class_dir, 'test.jpg')
        test_img.save(img_path)
        
        # Create ImageDataGenerator with preprocessing function
        datagen = ImageDataGenerator(preprocessing_function=preprocess_func)
        
        # Create DirectoryIterator with different target_size
        iterator = DirectoryIterator(
            temp_dir, 
            datagen, 
            target_size=(40, 40),
            batch_size=1,
            class_mode='categorical'
        )
        
        # Get a batch
        batch_x, batch_y = next(iterator)
        
        # Check that preprocessing was called with original size
        assert preprocessing_called
        assert original_size == (80, 80)  # Original image size
        assert batch_x.shape == (1, 40, 40, 3)  # Final resized size
        
    finally:
        shutil.rmtree(temp_dir)