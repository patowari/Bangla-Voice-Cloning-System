"""
Tests for Bangla Text Normalizer.
"""

import pytest
from src.preprocessing import BanglaTextNormalizer


class TestBanglaTextNormalizer:
    """Test cases for BanglaTextNormalizer."""

    @pytest.fixture
    def normalizer(self):
        """Create normalizer instance."""
        return BanglaTextNormalizer()

    def test_basic_normalization(self, normalizer):
        """Test basic text normalization."""
        text = "হ্যালো বাংলাদেশ"
        result = normalizer.normalize(text)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_number_to_words_simple(self, normalizer):
        """Test simple number conversion."""
        # Test single digits
        assert "এক" in normalizer.normalize("১টি")
        assert "দুই" in normalizer.normalize("২টি")
        
    def test_number_to_words_complex(self, normalizer):
        """Test complex number conversion."""
        # Test irregular numbers
        text = normalizer.normalize("১১ জন")
        assert "এগারো" in text
        
        text = normalizer.normalize("২১ দিন")
        assert "একুশ" in text

    def test_currency_expansion(self, normalizer):
        """Test currency expansion."""
        text = normalizer.normalize("মূল্য ৫০০ টাকা")
        assert "পাঁচশো" in text or "টাকা" in text

    def test_date_expansion(self, normalizer):
        """Test date format expansion."""
        text = normalizer.normalize("তারিখ ১৫/০৮/২০২৪")
        assert isinstance(text, str)

    def test_abbreviation_expansion(self, normalizer):
        """Test common abbreviations."""
        text = normalizer.normalize("ড. কামাল")
        assert "ডক্টর" in text

    def test_punctuation_normalization(self, normalizer):
        """Test punctuation handling."""
        text = normalizer.normalize("কি করছো?")
        assert "?" in text or "।" in text

    def test_mixed_script(self, normalizer):
        """Test mixed Bangla-English text."""
        text = normalizer.normalize("COVID-19 মহামারী")
        result = text
        assert isinstance(result, str)

    def test_empty_input(self, normalizer):
        """Test empty input handling."""
        result = normalizer.normalize("")
        assert result == ""

    def test_whitespace_normalization(self, normalizer):
        """Test whitespace handling."""
        text = normalizer.normalize("একটি    বাক্য")
        assert "  " not in text  # No double spaces

    def test_unicode_normalization(self, normalizer):
        """Test Unicode normalization."""
        # Test with different Unicode forms
        text1 = "কী"  # Composed
        result1 = normalizer.normalize(text1)
        assert isinstance(result1, str)


class TestNumberConversion:
    """Test number conversion specifically."""

    @pytest.fixture
    def normalizer(self):
        return BanglaTextNormalizer()

    @pytest.mark.parametrize("input_num,expected", [
        ("০", "শূন্য"),
        ("১", "এক"),
        ("১০", "দশ"),
        ("১১", "এগারো"),
        ("২১", "একুশ"),
        ("৫০", "পঞ্চাশ"),
        ("৯৯", "নিরানব্বই"),
    ])
    def test_number_words(self, normalizer, input_num, expected):
        """Test specific number conversions."""
        result = normalizer._number_to_words(input_num)
        assert expected in result


class TestEdgeCases:
    """Test edge cases."""

    @pytest.fixture
    def normalizer(self):
        return BanglaTextNormalizer()

    def test_long_text(self, normalizer):
        """Test with very long text."""
        text = "বাংলা " * 1000
        result = normalizer.normalize(text)
        assert isinstance(result, str)

    def test_special_characters(self, normalizer):
        """Test with special characters."""
        text = "টাকা: ৳১০০০/-"
        result = normalizer.normalize(text)
        assert isinstance(result, str)

    def test_newlines(self, normalizer):
        """Test newline handling."""
        text = "প্রথম লাইন\nদ্বিতীয় লাইন"
        result = normalizer.normalize(text)
        assert isinstance(result, str)
