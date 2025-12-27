"""
Bangla Grapheme-to-Phoneme (G2P) Converter for TTS.

Handles:
- Bangla character to IPA phoneme mapping
- Inherent vowel (অ/schwa) rules
- Schwa deletion (হসন্ত)
- Conjunct (যুক্তবর্ণ) decomposition
- Chandrabindu (ঁ) and nasalization
- Visarga (ঃ) handling
- Stress and intonation markers
"""

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

from loguru import logger


class PhonemeSet(Enum):
    """Available phoneme sets."""
    IPA_BANGLA = "ipa_bangla"       # Standard IPA for Bangla
    ESPEAK_BN = "espeak_bn"          # eSpeak-compatible
    ARPABET_BN = "arpabet_bn"        # ARPAbet-style for Bangla


@dataclass
class G2PConfig:
    """Configuration for G2P conversion."""
    phoneme_set: PhonemeSet = PhonemeSet.IPA_BANGLA
    handle_schwa: bool = True
    handle_conjuncts: bool = True
    handle_chandrabindu: bool = True
    handle_visarga: bool = True
    add_word_boundaries: bool = True
    add_stress_markers: bool = False
    preserve_punctuation: bool = True


class BanglaG2P:
    """
    Bangla Grapheme-to-Phoneme converter.
    
    Converts Bangla text to phoneme sequences suitable for TTS models.
    
    Example:
        >>> g2p = BanglaG2P()
        >>> phonemes = g2p.convert("বাংলা")
        >>> print(phonemes)
        ['b', 'a', 'ŋ', 'l', 'a']
    """

    # ==================== Vowels (স্বরবর্ণ) ====================
    # Independent vowels
    VOWELS = {
        'অ': 'ɔ',    # Open-mid back rounded (inherent vowel sound)
        'আ': 'a',    # Open front unrounded
        'ই': 'i',    # Close front unrounded
        'ঈ': 'i',    # Close front unrounded (long, but same phoneme in modern Bangla)
        'উ': 'u',    # Close back rounded
        'ঊ': 'u',    # Close back rounded (long)
        'ঋ': 'ri',   # Vocalic r (pronounced as ri)
        'এ': 'e',    # Close-mid front unrounded
        'ঐ': 'oi',   # Diphthong
        'ও': 'o',    # Close-mid back rounded
        'ঔ': 'ou',   # Diphthong
    }

    # Dependent vowel signs (কার)
    VOWEL_SIGNS = {
        'া': 'a',    # আ-কার
        'ি': 'i',    # হ্রস্ব ই-কার
        'ী': 'i',    # দীর্ঘ ঈ-কার
        'ু': 'u',    # হ্রস্ব উ-কার
        'ূ': 'u',    # দীর্ঘ ঊ-কার
        'ৃ': 'ri',   # ঋ-কার
        'ে': 'e',    # এ-কার
        'ৈ': 'oi',   # ঐ-কার
        'ো': 'o',    # ও-কার (composed: ে + া)
        'ৌ': 'ou',   # ঔ-কার (composed: ে + ৗ)
        'ৗ': 'ou',   # ঔ-length mark
    }

    # ==================== Consonants (ব্যঞ্জনবর্ণ) ====================
    CONSONANTS = {
        # Velars (কণ্ঠ্য)
        'ক': 'k',    # Voiceless velar stop
        'খ': 'kʰ',   # Aspirated voiceless velar stop
        'গ': 'g',    # Voiced velar stop
        'ঘ': 'gʰ',   # Aspirated voiced velar stop
        'ঙ': 'ŋ',    # Velar nasal

        # Palatals (তালব্য)
        'চ': 'tʃ',   # Voiceless palato-alveolar affricate
        'ছ': 'tʃʰ',  # Aspirated
        'জ': 'dʒ',   # Voiced palato-alveolar affricate
        'ঝ': 'dʒʰ',  # Aspirated
        'ঞ': 'n',    # Palatal nasal (often pronounced as n)

        # Retroflexes (মূর্ধন্য)
        'ট': 'ʈ',    # Voiceless retroflex stop
        'ঠ': 'ʈʰ',   # Aspirated
        'ড': 'ɖ',    # Voiced retroflex stop
        'ঢ': 'ɖʰ',   # Aspirated
        'ণ': 'n',    # Retroflex nasal (often pronounced as n)

        # Dentals (দন্ত্য)
        'ত': 't̪',    # Voiceless dental stop
        'থ': 't̪ʰ',   # Aspirated
        'দ': 'd̪',    # Voiced dental stop
        'ধ': 'd̪ʰ',   # Aspirated
        'ন': 'n',    # Dental nasal

        # Labials (ওষ্ঠ্য)
        'প': 'p',    # Voiceless bilabial stop
        'ফ': 'pʰ',   # Aspirated (sometimes f in loanwords)
        'ব': 'b',    # Voiced bilabial stop
        'ভ': 'bʰ',   # Aspirated
        'ম': 'm',    # Bilabial nasal

        # Semi-vowels and others
        'য': 'dʒ',   # At word start, else j
        'য়': 'j',    # য with nuqta - always y sound
        'র': 'r',    # Alveolar trill/tap
        'ল': 'l',    # Alveolar lateral
        'শ': 'ʃ',    # Voiceless palato-alveolar fricative
        'ষ': 'ʃ',    # Same as শ in modern Bangla
        'স': 's',    # Voiceless alveolar fricative
        'হ': 'h',    # Voiceless glottal fricative

        # Special consonants
        'ড়': 'ɽ',    # Retroflex flap
        'ঢ়': 'ɽʰ',   # Aspirated retroflex flap
        'ৎ': 't',    # Khanda ta

        # Anusvara, Visarga, Chandrabindu
        'ং': 'ŋ',    # Anusvara (velar nasal)
        'ঃ': 'h',    # Visarga (voiceless glottal)
        'ঁ': '̃',     # Chandrabindu (nasalization of preceding vowel)
    }

    # ==================== Common Conjuncts (যুক্তবর্ণ) ====================
    # These are decomposed to their constituent consonants
    COMMON_CONJUNCTS = {
        'ক্ক': 'k.k',
        'ক্ট': 'k.ʈ',
        'ক্ত': 'k.t̪',
        'ক্ম': 'k.m',
        'ক্য': 'k.j',
        'ক্র': 'k.r',
        'ক্ল': 'k.l',
        'ক্ষ': 'k.kʰ',  # ক + ষ, but pronounced kkho
        'ক্ষ্ম': 'k.kʰ.m',
        
        'খ্য': 'kʰ.j',
        'খ্র': 'kʰ.r',
        
        'গ্গ': 'g.g',
        'গ্ধ': 'g.d̪ʰ',
        'গ্ন': 'g.n',
        'গ্ম': 'g.m',
        'গ্য': 'g.j',
        'গ্র': 'g.r',
        'গ্ল': 'g.l',
        
        'ঘ্ন': 'gʰ.n',
        'ঘ্য': 'gʰ.j',
        'ঘ্র': 'gʰ.r',
        
        'ঙ্ক': 'ŋ.k',
        'ঙ্খ': 'ŋ.kʰ',
        'ঙ্গ': 'ŋ.g',
        'ঙ্ঘ': 'ŋ.gʰ',
        'ঙ্ম': 'ŋ.m',
        
        'চ্চ': 'tʃ.tʃ',
        'চ্ছ': 'tʃ.tʃʰ',
        'চ্ঞ': 'tʃ.n',
        'চ্য': 'tʃ.j',
        
        'জ্জ': 'dʒ.dʒ',
        'জ্ঝ': 'dʒ.dʒʰ',
        'জ্ঞ': 'g.g',  # Special: জ + ঞ = গ্যঁ
        'জ্য': 'dʒ.j',
        'জ্র': 'dʒ.r',
        
        'ঞ্চ': 'n.tʃ',
        'ঞ্ছ': 'n.tʃʰ',
        'ঞ্জ': 'n.dʒ',
        'ঞ্ঝ': 'n.dʒʰ',
        
        'ট্ট': 'ʈ.ʈ',
        'ট্য': 'ʈ.j',
        'ট্র': 'ʈ.r',
        
        'ড্ড': 'ɖ.ɖ',
        'ড্য': 'ɖ.j',
        'ড্র': 'ɖ.r',
        
        'ণ্ট': 'n.ʈ',
        'ণ্ঠ': 'n.ʈʰ',
        'ণ্ড': 'n.ɖ',
        'ণ্ঢ': 'n.ɖʰ',
        'ণ্ণ': 'n.n',
        'ণ্য': 'n.j',
        
        'ত্ত': 't̪.t̪',
        'ত্থ': 't̪.t̪ʰ',
        'ত্ন': 't̪.n',
        'ত্ম': 't̪.m',
        'ত্য': 't̪.j',
        'ত্র': 't̪.r',
        
        'থ্য': 't̪ʰ.j',
        'থ্র': 't̪ʰ.r',
        
        'দ্দ': 'd̪.d̪',
        'দ্ধ': 'd̪.d̪ʰ',
        'দ্ব': 'd̪.b',
        'দ্ভ': 'd̪.bʰ',
        'দ্ম': 'd̪.m',
        'দ্য': 'd̪.j',
        'দ্র': 'd̪.r',
        
        'ধ্ন': 'd̪ʰ.n',
        'ধ্য': 'd̪ʰ.j',
        'ধ্র': 'd̪ʰ.r',
        
        'ন্ট': 'n.ʈ',
        'ন্ঠ': 'n.ʈʰ',
        'ন্ড': 'n.ɖ',
        'ন্ঢ': 'n.ɖʰ',
        'ন্ত': 'n.t̪',
        'ন্থ': 'n.t̪ʰ',
        'ন্দ': 'n.d̪',
        'ন্ধ': 'n.d̪ʰ',
        'ন্ন': 'n.n',
        'ন্ম': 'n.m',
        'ন্য': 'n.j',
        
        'প্ট': 'p.ʈ',
        'প্ত': 'p.t̪',
        'প্প': 'p.p',
        'প্য': 'p.j',
        'প্র': 'p.r',
        'প্ল': 'p.l',
        'প্স': 'p.s',
        
        'ফ্য': 'pʰ.j',
        'ফ্র': 'pʰ.r',
        'ফ্ল': 'pʰ.l',
        
        'ব্ব': 'b.b',
        'ব্দ': 'b.d̪',
        'ব্ধ': 'b.d̪ʰ',
        'ব্য': 'b.j',
        'ব্র': 'b.r',
        'ব্ল': 'b.l',
        
        'ভ্য': 'bʰ.j',
        'ভ্র': 'bʰ.r',
        
        'ম্ন': 'm.n',
        'ম্প': 'm.p',
        'ম্ফ': 'm.pʰ',
        'ম্ব': 'm.b',
        'ম্ভ': 'm.bʰ',
        'ম্ম': 'm.m',
        'ম্য': 'm.j',
        'ম্র': 'm.r',
        'ম্ল': 'm.l',
        
        'য্য': 'j.j',
        
        'র্ক': 'r.k',
        'র্খ': 'r.kʰ',
        'র্গ': 'r.g',
        'র্ঘ': 'r.gʰ',
        'র্চ': 'r.tʃ',
        'র্ছ': 'r.tʃʰ',
        'র্জ': 'r.dʒ',
        'র্ঝ': 'r.dʒʰ',
        'র্ট': 'r.ʈ',
        'র্ঠ': 'r.ʈʰ',
        'র্ড': 'r.ɖ',
        'র্ঢ': 'r.ɖʰ',
        'র্ণ': 'r.n',
        'র্ত': 'r.t̪',
        'র্থ': 'r.t̪ʰ',
        'র্দ': 'r.d̪',
        'র্ধ': 'r.d̪ʰ',
        'র্ন': 'r.n',
        'র্প': 'r.p',
        'র্ফ': 'r.pʰ',
        'র্ব': 'r.b',
        'র্ভ': 'r.bʰ',
        'র্ম': 'r.m',
        'র্য': 'r.j',
        'র্ল': 'r.l',
        'র্শ': 'r.ʃ',
        'র্ষ': 'r.ʃ',
        'র্স': 'r.s',
        'র্হ': 'r.h',
        
        'ল্ক': 'l.k',
        'ল্গ': 'l.g',
        'ল্ট': 'l.ʈ',
        'ল্ড': 'l.ɖ',
        'ল্প': 'l.p',
        'ল্ফ': 'l.pʰ',
        'ল্ব': 'l.b',
        'ল্ম': 'l.m',
        'ল্য': 'l.j',
        'ল্ল': 'l.l',
        
        'শ্চ': 'ʃ.tʃ',
        'শ্ছ': 'ʃ.tʃʰ',
        'শ্ন': 'ʃ.n',
        'শ্ম': 'ʃ.m',
        'শ্য': 'ʃ.j',
        'শ্র': 'ʃ.r',
        'শ্ল': 'ʃ.l',
        
        'ষ্ক': 'ʃ.k',
        'ষ্ট': 'ʃ.ʈ',
        'ষ্ঠ': 'ʃ.ʈʰ',
        'ষ্ণ': 'ʃ.n',
        'ষ্প': 'ʃ.p',
        'ষ্ফ': 'ʃ.pʰ',
        'ষ্ম': 'ʃ.m',
        'ষ্য': 'ʃ.j',
        
        'স্ক': 's.k',
        'স্খ': 's.kʰ',
        'স্ট': 's.ʈ',
        'স্ত': 's.t̪',
        'স্থ': 's.t̪ʰ',
        'স্ন': 's.n',
        'স্প': 's.p',
        'স্ফ': 's.pʰ',
        'স্ব': 's.b',
        'স্ম': 's.m',
        'স্য': 's.j',
        'স্র': 's.r',
        'স্ল': 's.l',
        
        'হ্ণ': 'h.n',
        'হ্ন': 'h.n',
        'হ্ম': 'h.m',
        'হ্য': 'h.j',
        'হ্র': 'h.r',
        'হ্ল': 'h.l',
    }

    # Hosonto (্) - halant, suppresses inherent vowel
    HOSONTO = '্'

    # Punctuation to phoneme (for prosody)
    PUNCTUATION = {
        '।': '<DARI>',       # Full stop (dari)
        ',': '<COMMA>',      # Short pause
        ';': '<SEMICOLON>',  # Medium pause
        '!': '<EXCLAIM>',    # Exclamation (rising-falling)
        '?': '<QUESTION>',   # Question (rising)
        ':': '<COLON>',      # Pause
        '-': '<PAUSE>',      # Hyphen pause
        '—': '<LPAUSE>',     # Long pause
    }

    def __init__(self, config: G2PConfig | None = None):
        """Initialize G2P converter."""
        self.config = config or G2PConfig()
        self._build_phoneme_map()
        logger.info(f"BanglaG2P initialized with phoneme set: {self.config.phoneme_set.value}")

    def _build_phoneme_map(self) -> None:
        """Build complete phoneme mapping based on configuration."""
        # Combine all maps
        self.char_to_phoneme = {}
        self.char_to_phoneme.update(self.VOWELS)
        self.char_to_phoneme.update(self.VOWEL_SIGNS)
        self.char_to_phoneme.update(self.CONSONANTS)
        
        # Build conjunct lookup (sorted by length for longest-match-first)
        self.conjunct_list = sorted(
            self.COMMON_CONJUNCTS.items(),
            key=lambda x: len(x[0]),
            reverse=True
        )
        
        # Build unique phoneme inventory
        self._build_phoneme_inventory()

    def _build_phoneme_inventory(self) -> None:
        """Build the complete phoneme inventory."""
        phonemes = set()
        
        for p in self.char_to_phoneme.values():
            if '.' in p:
                phonemes.update(p.split('.'))
            else:
                phonemes.add(p)
        
        for p in self.COMMON_CONJUNCTS.values():
            phonemes.update(p.split('.'))
        
        # Add special symbols
        phonemes.add('<SIL>')      # Silence
        phonemes.add('<PAD>')      # Padding
        phonemes.add('<UNK>')      # Unknown
        phonemes.add('<BOS>')      # Beginning of sequence
        phonemes.add('<EOS>')      # End of sequence
        phonemes.add(' ')          # Word boundary
        
        self.phoneme_inventory = sorted(phonemes)
        self.phoneme_to_id = {p: i for i, p in enumerate(self.phoneme_inventory)}
        self.id_to_phoneme = {i: p for i, p in enumerate(self.phoneme_inventory)}
        
        logger.info(f"Phoneme inventory size: {len(self.phoneme_inventory)}")

    def convert(self, text: str) -> list[str]:
        """
        Convert Bangla text to phoneme sequence.
        
        Args:
            text: Input Bangla text
            
        Returns:
            List of phoneme symbols
        """
        phonemes = []
        words = text.split()
        
        for i, word in enumerate(words):
            word_phonemes = self._convert_word(word)
            phonemes.extend(word_phonemes)
            
            # Add word boundary
            if i < len(words) - 1 and self.config.add_word_boundaries:
                phonemes.append(' ')
        
        return phonemes

    def _convert_word(self, word: str) -> list[str]:
        """Convert a single word to phonemes."""
        phonemes = []
        i = 0
        
        while i < len(word):
            char = word[i]
            
            # Check for punctuation
            if char in self.PUNCTUATION:
                if self.config.preserve_punctuation:
                    phonemes.append(self.PUNCTUATION[char])
                i += 1
                continue
            
            # Check for conjuncts (longest match first)
            if self.config.handle_conjuncts:
                conjunct_found = False
                for conjunct, phoneme_seq in self.conjunct_list:
                    if word[i:].startswith(conjunct):
                        # Check if followed by hosonto (suppresses inherent vowel)
                        end_pos = i + len(conjunct)
                        has_hosonto = (end_pos < len(word) and word[end_pos] == self.HOSONTO)
                        
                        # Add phonemes from conjunct
                        for p in phoneme_seq.split('.'):
                            phonemes.append(p)
                        
                        # Add inherent vowel if no hosonto and no following vowel sign
                        if not has_hosonto and end_pos < len(word):
                            next_char = word[end_pos] if end_pos < len(word) else None
                            if next_char not in self.VOWEL_SIGNS and next_char != self.HOSONTO:
                                if self.config.handle_schwa:
                                    phonemes.append('ɔ')  # Inherent vowel
                        
                        i = end_pos
                        if has_hosonto:
                            i += 1  # Skip hosonto
                        conjunct_found = True
                        break
                
                if conjunct_found:
                    continue
            
            # Handle hosonto (halant)
            if char == self.HOSONTO:
                # Suppresses inherent vowel of previous consonant
                # Remove inherent vowel if we just added one
                if phonemes and phonemes[-1] == 'ɔ':
                    phonemes.pop()
                i += 1
                continue
            
            # Handle chandrabindu (nasalization)
            if char == 'ঁ' and self.config.handle_chandrabindu:
                # Nasalize the previous vowel
                if phonemes:
                    phonemes[-1] = phonemes[-1] + '̃'  # Add nasalization diacritic
                i += 1
                continue
            
            # Handle vowel signs (dependent vowels)
            if char in self.VOWEL_SIGNS:
                # Remove inherent vowel if present
                if phonemes and phonemes[-1] == 'ɔ':
                    phonemes.pop()
                phonemes.append(self.VOWEL_SIGNS[char])
                i += 1
                continue
            
            # Handle independent vowels
            if char in self.VOWELS:
                phonemes.append(self.VOWELS[char])
                i += 1
                continue
            
            # Handle consonants
            if char in self.CONSONANTS:
                phonemes.append(self.CONSONANTS[char])
                
                # Check for inherent vowel
                if self.config.handle_schwa:
                    next_char = word[i + 1] if i + 1 < len(word) else None
                    
                    # Add inherent vowel if:
                    # - Not followed by hosonto
                    # - Not followed by a vowel sign
                    # - Not at word end (schwa deletion at end is common)
                    should_add_schwa = (
                        next_char is not None and
                        next_char != self.HOSONTO and
                        next_char not in self.VOWEL_SIGNS and
                        next_char not in self.CONSONANTS  # Conjunct being formed
                    )
                    
                    # Handle word-final schwa deletion
                    if next_char is None and self._should_delete_final_schwa(word, i):
                        should_add_schwa = False
                    
                    if should_add_schwa:
                        phonemes.append('ɔ')
                
                i += 1
                continue
            
            # Unknown character - skip or add as-is
            if char.strip():
                logger.warning(f"Unknown character in G2P: '{char}' (U+{ord(char):04X})")
            i += 1
        
        return phonemes

    def _should_delete_final_schwa(self, word: str, pos: int) -> bool:
        """
        Determine if word-final schwa should be deleted.
        
        Bangla has complex schwa deletion rules. Word-final schwa is often deleted
        except in certain morphological contexts.
        """
        # Simple heuristic: delete final schwa for most words
        # More sophisticated rules would consider morphology
        return pos == len(word) - 1

    def phonemes_to_ids(self, phonemes: list[str]) -> list[int]:
        """Convert phoneme symbols to integer IDs."""
        return [
            self.phoneme_to_id.get(p, self.phoneme_to_id.get('<UNK>', 0))
            for p in phonemes
        ]

    def ids_to_phonemes(self, ids: list[int]) -> list[str]:
        """Convert integer IDs back to phoneme symbols."""
        return [self.id_to_phoneme.get(i, '<UNK>') for i in ids]

    def get_phoneme_vocabulary(self) -> list[str]:
        """Get the complete phoneme vocabulary."""
        return self.phoneme_inventory.copy()

    def get_vocab_size(self) -> int:
        """Get vocabulary size."""
        return len(self.phoneme_inventory)

    def text_to_sequence(self, text: str) -> list[int]:
        """
        Full pipeline: text -> phonemes -> IDs.
        
        This is the main method used by TTS models.
        """
        phonemes = self.convert(text)
        
        # Add BOS/EOS tokens
        if self.config.add_word_boundaries:
            phonemes = ['<BOS>'] + phonemes + ['<EOS>']
        
        return self.phonemes_to_ids(phonemes)

    def sequence_to_text(self, sequence: list[int]) -> str:
        """Convert ID sequence back to readable phoneme string."""
        phonemes = self.ids_to_phonemes(sequence)
        # Remove special tokens
        phonemes = [p for p in phonemes if not p.startswith('<')]
        return ' '.join(phonemes)


class BanglaPhonemeProcessor:
    """
    High-level processor that combines text normalization and G2P.
    
    This is the main class to use in the TTS pipeline.
    """

    def __init__(self):
        from .text_normalizer import BanglaTextNormalizer
        
        self.normalizer = BanglaTextNormalizer()
        self.g2p = BanglaG2P()

    def process(self, text: str) -> tuple[list[str], list[int]]:
        """
        Full processing pipeline.
        
        Args:
            text: Raw Bangla text
            
        Returns:
            Tuple of (phoneme list, phoneme ID list)
        """
        # Normalize text
        normalized = self.normalizer.normalize_for_tts(text)
        
        # Convert to phonemes
        phonemes = self.g2p.convert(normalized)
        ids = self.g2p.phonemes_to_ids(phonemes)
        
        return phonemes, ids

    def get_vocab_size(self) -> int:
        """Get phoneme vocabulary size."""
        return self.g2p.get_vocab_size()


def create_g2p(phoneme_set: str = "ipa_bangla") -> BanglaG2P:
    """Factory function to create G2P converter."""
    config = G2PConfig(phoneme_set=PhonemeSet(phoneme_set))
    return BanglaG2P(config)
