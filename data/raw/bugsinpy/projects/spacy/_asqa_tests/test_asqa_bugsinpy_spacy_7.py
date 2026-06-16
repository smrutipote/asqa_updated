import pytest
import sys
import os

# Add the spacy-examples directory to the path to import the buggy filter_spans
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

try:
    from spacy.tokens import Span, Doc
    from spacy.vocab import Vocab
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False

# Import the buggy filter_spans from the examples
try:
    from examples.information_extraction.entity_relations import filter_spans as buggy_filter_spans
    BUGGY_FILTER_AVAILABLE = True
except ImportError:
    BUGGY_FILTER_AVAILABLE = False
    # Fallback implementation of the buggy version
    def buggy_filter_spans(spans):
        get_sort_key = lambda span: (span.end - span.start, -span.start)
        sorted_spans = sorted(spans, key=get_sort_key, reverse=True)
        result = []
        seen_tokens = set()
        for span in sorted_spans:
            if span.start not in seen_tokens and span.end - 1 not in seen_tokens:
                result.append(span)
            seen_tokens.update(range(span.start, span.end))
        result = sorted(result, key=lambda span: span.start)
        return result


@pytest.mark.skipif(not SPACY_AVAILABLE, reason="spaCy not available")
def test_filter_spans_overlapping_same_length():
    """Test that filter_spans handles overlapping spans of same length correctly."""
    vocab = Vocab()
    doc = Doc(vocab, words=["The", "quick", "brown", "fox", "jumps"])
    
    # Create overlapping spans of same length (2 tokens each)
    span1 = Span(doc, 0, 2, label="SPAN1")  # "The quick"
    span2 = Span(doc, 1, 3, label="SPAN2")  # "quick brown"
    span3 = Span(doc, 2, 4, label="SPAN3")  # "brown fox"
    
    spans = [span1, span2, span3]
    filtered = buggy_filter_spans(spans)
    
    # With the bug, the negative start index sorting may cause unexpected behavior
    # The function should prefer earlier spans when lengths are equal
    assert len(filtered) == 2
    assert span1 in filtered  # Should keep the first span
    assert span3 in filtered  # Should keep the non-overlapping span
    assert span2 not in filtered  # Should remove the middle overlapping span


@pytest.mark.skipif(not SPACY_AVAILABLE, reason="spaCy not available")
def test_filter_spans_boundary_inclusion_bug():
    """Test the boundary inclusion bug in the examples version."""
    vocab = Vocab()
    doc = Doc(vocab, words=["A", "B", "C", "D", "E"])
    
    # Create spans that share boundary tokens
    span1 = Span(doc, 0, 3, label="SPAN1")  # "A B C" (tokens 0,1,2)
    span2 = Span(doc, 2, 5, label="SPAN2")  # "C D E" (tokens 2,3,4)
    
    spans = [span1, span2]
    filtered = buggy_filter_spans(spans)
    
    # The bug should cause both spans to be included even though they overlap
    # because the boundary check is inconsistent with the seen_tokens update
    assert len(filtered) == 2  # Bug: should be 1 but buggy version returns 2
    assert span1 in filtered
    assert span2 in filtered


@pytest.mark.skipif(not SPACY_AVAILABLE, reason="spaCy not available")
def test_filter_spans_negative_start_sorting():
    """Test that negative start index sorting affects span selection order."""
    vocab = Vocab()
    doc = Doc(vocab, words=["One", "Two", "Three", "Four", "Five"])
    
    # Create spans with same length but different start positions
    span1 = Span(doc, 1, 3, label="SPAN1")  # "Two Three" (start=1)
    span2 = Span(doc, 0, 2, label="SPAN2")  # "One Two" (start=0)
    span3 = Span(doc, 3, 5, label="SPAN3")  # "Four Five" (start=3)
    
    spans = [span1, span2, span3]  # Intentionally out of order
    filtered = buggy_filter_spans(spans)
    
    # With negative start sorting, span2 (start=0) should be preferred over span1 (start=1)
    # when they have the same length and overlap
    assert len(filtered) == 2
    assert span2 in filtered  # Should keep span with earlier start (0)
    assert span3 in filtered  # Should keep non-overlapping span
    assert span1 not in filtered  # Should remove span with later start (1)


def test_filter_spans_empty_input():
    """Test filter_spans with empty input."""
    filtered = buggy_filter_spans([])
    assert filtered == []


@pytest.mark.skipif(not SPACY_AVAILABLE, reason="spaCy not available")
def test_filter_spans_single_span():
    """Test filter_spans with single span."""
    vocab = Vocab()
    doc = Doc(vocab, words=["Single", "span"])
    span = Span(doc, 0, 2, label="SINGLE")
    
    filtered = buggy_filter_spans([span])
    assert len(filtered) == 1
    assert filtered[0] == span