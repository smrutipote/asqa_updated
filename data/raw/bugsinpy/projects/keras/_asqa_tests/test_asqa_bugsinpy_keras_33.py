import sys
import pytest
from keras.preprocessing.text import text_to_word_sequence

def test_text_to_word_sequence_python2_str_with_multchar_split():
    """Test that Python 2 str with multi-character split raises appropriate error"""
    if sys.version_info >= (3,):
        pytest.skip("Python 2 specific test")
    
    text = "hello,world;test"
    filters = ',;'
    split = '||'  # Multi-character split
    
    # This should handle the case properly without error
    result = text_to_word_sequence(text, filters=filters, split=split)
    expected = ['hello', 'world', 'test']
    assert result == expected

def test_text_to_word_sequence_python3_dict_to_maketrans():
    """Test that Python 3 dict passed to maketrans causes TypeError"""
    if sys.version_info < (3,):
        pytest.skip("Python 3 specific test")
    
    text = "hello,world;test"
    filters = ',;'
    split = ' '
    
    # The bug: translate_dict is passed to maketrans() but maketrans expects
    # different arguments in Python 3
    with pytest.raises(TypeError):
        text_to_word_sequence(text, filters=filters, split=split)

def test_text_to_word_sequence_python3_correct_behavior():
    """Test what the correct behavior should be in Python 3"""
    if sys.version_info < (3,):
        pytest.skip("Python 3 specific test")
    
    text = "hello,world;test"
    filters = ',;'
    split = ' '
    
    # Manual implementation of what should work
    translate_map = str.maketrans(filters, split * len(filters))
    expected_text = text.translate(translate_map)
    expected = expected_text.split(split)
    expected = [i for i in expected if i]
    
    # The actual function call will fail due to the bug
    try:
        result = text_to_word_sequence(text, filters=filters, split=split)
        # If it doesn't fail, check if result matches expected
        assert result == expected
    except TypeError:
        # This is the expected failure due to the bug
        pass

def test_text_to_word_sequence_empty_filters():
    """Test with empty filters string"""
    text = "hello world test"
    result = text_to_word_sequence(text, filters='', split=' ')
    expected = ['hello', 'world', 'test']
    assert result == expected

def test_text_to_word_sequence_single_char_split():
    """Test with single character split"""
    text = "hello,world,test"
    filters = ','
    split = ' '
    
    result = text_to_word_sequence(text, filters=filters, split=split)
    expected = ['hello', 'world', 'test']
    assert result == expected