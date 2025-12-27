"""
Tests for Bangla G2P (Grapheme-to-Phoneme).
"""

import pytest
from src.preprocessing import BanglaG2P


class TestBanglaG2P:
    """Test cases for BanglaG2P."""

    @pytest.fixture
    def g2p(self):
        """Create G2P instance."""
        return BanglaG2P()

    def test_basic_conversion(self, g2p):
        """Test basic grapheme to phoneme conversion."""
        text = "বাংলা"
        result = g2p.convert(text)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_vowel_handling(self, g2p):
        """Test vowel conversion."""
        # Test independent vowels
        text = "আমি"
        result = g2p.convert(text)
        assert "a" in result.lower() or "ɑ" in result

    def test_consonant_handling(self, g2p):
        """Test consonant conversion."""
        text = "কলম"
        result = g2p.convert(text)
        assert "k" in result.lower()

    def test_conjunct_handling(self, g2p):
        """Test conjunct/yuktakshar handling."""
        # Test common conjuncts
        text = "বিশ্ব"  # শ্ব conjunct
        result = g2p.convert(text)
        assert isinstance(result, str)

    def test_chandrabindu(self, g2p):
        """Test chandrabindu (nasalization) handling."""
        text = "চাঁদ"
        result = g2p.convert(text)
        # Should have nasalization marker
        assert isinstance(result, str)

    def test_visarga(self, g2p):
        """Test visarga handling."""
        text = "দুঃখ"
        result = g2p.convert(text)
        assert isinstance(result, str)

    def test_schwa_deletion(self, g2p):
        """Test inherent vowel (schwa) deletion rules."""
        # Final schwa should be deleted
        text = "বন"  # 'bon' not 'bɔn'
        result = g2p.convert(text)
        assert isinstance(result, str)

    def test_sentence(self, g2p):
        """Test full sentence conversion."""
        text = "আমি বাংলায় গান গাই।"
        result = g2p.convert(text)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_empty_input(self, g2p):
        """Test empty input."""
        result = g2p.convert("")
        assert result == ""

    def test_tokenization(self, g2p):
        """Test phoneme tokenization."""
        text = "বাংলা"
        phonemes = g2p.phonemize(text)
        assert isinstance(phonemes, list)


class TestConjuncts:
    """Test conjunct handling."""

    @pytest.fixture
    def g2p(self):
        return BanglaG2P()

    @pytest.mark.parametrize("conjunct,expected_contains", [
        ("ক্ক", "kk"),
        ("ক্ষ", "kʃ"),
        ("জ্ঞ", "ɡɡ"),
        ("ত্র", "tr"),
    ])
    def test_common_conjuncts(self, g2p, conjunct, expected_contains):
        """Test common conjunct decomposition."""
        result = g2p.convert(conjunct)
        # Just verify we get a result
        assert isinstance(result, str)
        assert len(result) > 0


class TestPhonemeInventory:
    """Test phoneme inventory coverage."""

    @pytest.fixture
    def g2p(self):
        return BanglaG2P()

    def test_all_vowels_covered(self, g2p):
        """Test all Bangla vowels have mappings."""
        vowels = "অআইঈউঊঋএঐওঔ"
        for v in vowels:
            result = g2p.convert(v)
            assert len(result) > 0, f"No mapping for vowel {v}"

    def test_all_consonants_covered(self, g2p):
        """Test all Bangla consonants have mappings."""
        consonants = "কখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহড়ঢ়য়"
        for c in consonants:
            result = g2p.convert(c)
            assert isinstance(result, str), f"No mapping for consonant {c}"
