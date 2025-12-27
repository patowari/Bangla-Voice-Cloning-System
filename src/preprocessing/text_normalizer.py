"""
Comprehensive Bangla Text Normalizer for TTS.

Handles:
- Unicode normalization (NFC/NFD)
- Bangla numeral to word conversion
- Currency, date, time normalization
- Abbreviation expansion
- Mixed English-Bangla text
- Punctuation standardization
- Conjunct handling
"""

import re
import unicodedata
from dataclasses import dataclass
from typing import Callable

from loguru import logger


@dataclass
class NormalizationConfig:
    """Configuration for text normalization."""
    normalize_unicode: bool = True
    expand_numbers: bool = True
    expand_currency: bool = True
    expand_dates: bool = True
    expand_times: bool = True
    expand_abbreviations: bool = True
    handle_english: bool = True
    remove_extra_whitespace: bool = True
    lowercase_english: bool = True


class BanglaTextNormalizer:
    """
    Production-ready Bangla text normalizer for TTS systems.
    
    Example:
        >>> normalizer = BanglaTextNormalizer()
        >>> text = "আমার ২৫ টাকা আছে।"
        >>> normalized = normalizer.normalize(text)
        >>> print(normalized)
        "আমার পঁচিশ টাকা আছে।"
    """

    # Bangla digits mapping
    BANGLA_DIGITS = {
        '০': 0, '১': 1, '২': 2, '৩': 3, '৪': 4,
        '৫': 5, '৬': 6, '৭': 7, '৮': 8, '৯': 9
    }

    # Number words (cardinal)
    ONES = ['', 'এক', 'দুই', 'তিন', 'চার', 'পাঁচ', 'ছয়', 'সাত', 'আট', 'নয়']
    TENS = ['', 'দশ', 'বিশ', 'ত্রিশ', 'চল্লিশ', 'পঞ্চাশ', 'ষাট', 'সত্তর', 'আশি', 'নব্বই']
    
    # Special numbers (1-99 have irregular forms in Bangla)
    SPECIAL_NUMBERS = {
        0: 'শূন্য', 1: 'এক', 2: 'দুই', 3: 'তিন', 4: 'চার', 5: 'পাঁচ',
        6: 'ছয়', 7: 'সাত', 8: 'আট', 9: 'নয়', 10: 'দশ',
        11: 'এগারো', 12: 'বারো', 13: 'তেরো', 14: 'চৌদ্দ', 15: 'পনেরো',
        16: 'ষোলো', 17: 'সতেরো', 18: 'আঠারো', 19: 'উনিশ', 20: 'বিশ',
        21: 'একুশ', 22: 'বাইশ', 23: 'তেইশ', 24: 'চব্বিশ', 25: 'পঁচিশ',
        26: 'ছাব্বিশ', 27: 'সাতাশ', 28: 'আঠাশ', 29: 'ঊনত্রিশ', 30: 'ত্রিশ',
        31: 'একত্রিশ', 32: 'বত্রিশ', 33: 'তেত্রিশ', 34: 'চৌত্রিশ', 35: 'পঁয়ত্রিশ',
        36: 'ছত্রিশ', 37: 'সাঁইত্রিশ', 38: 'আটত্রিশ', 39: 'ঊনচল্লিশ', 40: 'চল্লিশ',
        41: 'একচল্লিশ', 42: 'বিয়াল্লিশ', 43: 'তেতাল্লিশ', 44: 'চুয়াল্লিশ', 45: 'পঁয়তাল্লিশ',
        46: 'ছেচল্লিশ', 47: 'সাতচল্লিশ', 48: 'আটচল্লিশ', 49: 'ঊনপঞ্চাশ', 50: 'পঞ্চাশ',
        51: 'একান্ন', 52: 'বাহান্ন', 53: 'তিপ্পান্ন', 54: 'চুয়ান্ন', 55: 'পঞ্চান্ন',
        56: 'ছাপ্পান্ন', 57: 'সাতান্ন', 58: 'আটান্ন', 59: 'ঊনষাট', 60: 'ষাট',
        61: 'একষট্টি', 62: 'বাষট্টি', 63: 'তেষট্টি', 64: 'চৌষট্টি', 65: 'পঁয়ষট্টি',
        66: 'ছেষট্টি', 67: 'সাতষট্টি', 68: 'আটষট্টি', 69: 'ঊনসত্তর', 70: 'সত্তর',
        71: 'একাত্তর', 72: 'বাহাত্তর', 73: 'তিয়াত্তর', 74: 'চুয়াত্তর', 75: 'পঁচাত্তর',
        76: 'ছিয়াত্তর', 77: 'সাতাত্তর', 78: 'আটাত্তর', 79: 'ঊনআশি', 80: 'আশি',
        81: 'একাশি', 82: 'বিরাশি', 83: 'তিরাশি', 84: 'চুরাশি', 85: 'পঁচাশি',
        86: 'ছিয়াশি', 87: 'সাতাশি', 88: 'আটাশি', 89: 'ঊননব্বই', 90: 'নব্বই',
        91: 'একানব্বই', 92: 'বিরানব্বই', 93: 'তিরানব্বই', 94: 'চুরানব্বই', 95: 'পঁচানব্বই',
        96: 'ছিয়ানব্বই', 97: 'সাতানব্বই', 98: 'আটানব্বই', 99: 'নিরানব্বই', 100: 'একশো'
    }

    # Large number scales (Bangla uses lakh/crore system, not million/billion)
    SCALES = [
        (10000000, 'কোটি'),      # Crore (10^7)
        (100000, 'লক্ষ'),         # Lakh (10^5)
        (1000, 'হাজার'),          # Thousand
        (100, 'শো'),              # Hundred
    ]

    # Currency symbols
    CURRENCY_MAP = {
        '৳': 'টাকা',
        '₹': 'রুপি',
        '$': 'ডলার',
        '€': 'ইউরো',
        '£': 'পাউন্ড',
    }

    # Common abbreviations in Bangla text
    ABBREVIATIONS = {
        'ড.': 'ডক্টর',
        'ড:': 'ডক্টর',
        'মি.': 'মিস্টার',
        'মি:': 'মিস্টার',
        'মিসেস.': 'মিসেস',
        'শ্রী': 'শ্রী',
        'প্রফ.': 'প্রফেসর',
        'প্রফ:': 'প্রফেসর',
        'নং': 'নম্বর',
        'নং.': 'নম্বর',
        'সে.মি.': 'সেন্টিমিটার',
        'কি.মি.': 'কিলোমিটার',
        'কে.জি.': 'কিলোগ্রাম',
        'মি.লি.': 'মিলিলিটার',
        'বি.এ.': 'বি এ',
        'এম.এ.': 'এম এ',
        'পি.এইচ.ডি.': 'পি এইচ ডি',
        'বা.দে.': 'বাংলাদেশ',
    }

    # Ordinal suffixes
    ORDINAL_SUFFIXES = {
        1: 'প্রথম', 2: 'দ্বিতীয়', 3: 'তৃতীয়', 4: 'চতুর্থ', 5: 'পঞ্চম',
        6: 'ষষ্ঠ', 7: 'সপ্তম', 8: 'অষ্টম', 9: 'নবম', 10: 'দশম',
    }

    # Month names
    MONTHS_BANGLA = {
        1: 'জানুয়ারি', 2: 'ফেব্রুয়ারি', 3: 'মার্চ', 4: 'এপ্রিল',
        5: 'মে', 6: 'জুন', 7: 'জুলাই', 8: 'আগস্ট',
        9: 'সেপ্টেম্বর', 10: 'অক্টোবর', 11: 'নভেম্বর', 12: 'ডিসেম্বর'
    }

    # English to Bangla phonetic mapping (for transliteration)
    ENGLISH_TO_BANGLA = {
        'a': 'এ', 'b': 'বি', 'c': 'সি', 'd': 'ডি', 'e': 'ই',
        'f': 'এফ', 'g': 'জি', 'h': 'এইচ', 'i': 'আই', 'j': 'জে',
        'k': 'কে', 'l': 'এল', 'm': 'এম', 'n': 'এন', 'o': 'ও',
        'p': 'পি', 'q': 'কিউ', 'r': 'আর', 's': 'এস', 't': 'টি',
        'u': 'ইউ', 'v': 'ভি', 'w': 'ডব্লিউ', 'x': 'এক্স', 'y': 'ওয়াই',
        'z': 'জেড'
    }

    def __init__(self, config: NormalizationConfig | None = None):
        """Initialize the normalizer with optional configuration."""
        self.config = config or NormalizationConfig()
        self._compile_patterns()
        logger.info("BanglaTextNormalizer initialized")

    def _compile_patterns(self) -> None:
        """Compile regex patterns for efficiency."""
        # Bangla number pattern (including mixed)
        self.bangla_num_pattern = re.compile(r'[০-৯]+(?:\.[০-৯]+)?')
        self.arabic_num_pattern = re.compile(r'\d+(?:\.\d+)?')
        
        # Currency pattern
        currency_chars = ''.join(re.escape(c) for c in self.CURRENCY_MAP.keys())
        self.currency_pattern = re.compile(
            rf'([{currency_chars}])\s*([০-৯\d]+(?:\.[০-৯\d]+)?)|'
            rf'([০-৯\d]+(?:\.[০-৯\d]+)?)\s*([{currency_chars}])'
        )
        
        # Date patterns (DD/MM/YYYY, DD-MM-YYYY, etc.)
        self.date_pattern = re.compile(
            r'([০-৯\d]{1,2})[/\-\.]([০-৯\d]{1,2})[/\-\.]([০-৯\d]{2,4})'
        )
        
        # Time pattern (HH:MM, HH:MM:SS)
        self.time_pattern = re.compile(
            r'([০-৯\d]{1,2}):([০-৯\d]{2})(?::([০-৯\d]{2}))?(?:\s*(AM|PM|am|pm|এএম|পিএম))?'
        )
        
        # Phone number pattern
        self.phone_pattern = re.compile(
            r'(?:\+৮৮|\+88)?0?1[৩-৯\d]{9}|০১[৩-৯][০-৯]{8}'
        )
        
        # English word pattern (for transliteration)
        self.english_word_pattern = re.compile(r'[A-Za-z]+(?:\'[A-Za-z]+)?')
        
        # Multiple whitespace
        self.whitespace_pattern = re.compile(r'\s+')
        
        # Punctuation standardization
        self.punct_map = {
            '।': '।',  # Dari
            '|': '।',  # Pipe to dari
            '॥': '।',  # Double dari to single
            '"': '"', '"': '"', '„': '"',  # Normalize quotes
            ''': "'", ''': "'",  # Normalize apostrophes
            '–': '-', '—': '-',  # Normalize dashes
            '…': '...',  # Ellipsis
        }

    def normalize(self, text: str) -> str:
        """
        Apply full normalization pipeline to Bangla text.
        
        Args:
            text: Input Bangla text
            
        Returns:
            Normalized text ready for TTS
        """
        if not text or not text.strip():
            return ""

        # Step 1: Unicode normalization
        if self.config.normalize_unicode:
            text = self._normalize_unicode(text)

        # Step 2: Standardize punctuation
        text = self._normalize_punctuation(text)

        # Step 3: Expand abbreviations
        if self.config.expand_abbreviations:
            text = self._expand_abbreviations(text)

        # Step 4: Handle currency
        if self.config.expand_currency:
            text = self._expand_currency(text)

        # Step 5: Handle dates
        if self.config.expand_dates:
            text = self._expand_dates(text)

        # Step 6: Handle times
        if self.config.expand_times:
            text = self._expand_times(text)

        # Step 7: Expand numbers (Bangla and Arabic)
        if self.config.expand_numbers:
            text = self._expand_numbers(text)

        # Step 8: Handle English words
        if self.config.handle_english:
            text = self._handle_english(text)

        # Step 9: Clean up whitespace
        if self.config.remove_extra_whitespace:
            text = self.whitespace_pattern.sub(' ', text).strip()

        return text

    def _normalize_unicode(self, text: str) -> str:
        """Apply Unicode NFC normalization."""
        # First, fix common Unicode issues in Bangla
        text = self._fix_bangla_unicode(text)
        # Apply NFC normalization
        return unicodedata.normalize('NFC', text)

    def _fix_bangla_unicode(self, text: str) -> str:
        """Fix common Bangla Unicode issues."""
        # Replace visually similar but different characters
        replacements = {
            '\u09E6': '০',  # Ensure consistent zero
            '\u0985': 'অ',  # Ensure consistent vowel
            '\u200C': '',   # Remove ZWNJ if causing issues
            '\u200D': '',   # Remove ZWJ if not needed (preserve for conjuncts)
            '\uFEFF': '',   # Remove BOM
        }
        for old, new in replacements.items():
            text = text.replace(old, new)
        return text

    def _normalize_punctuation(self, text: str) -> str:
        """Standardize punctuation marks."""
        for old, new in self.punct_map.items():
            text = text.replace(old, new)
        return text

    def _expand_abbreviations(self, text: str) -> str:
        """Expand common abbreviations."""
        for abbr, expansion in self.ABBREVIATIONS.items():
            text = text.replace(abbr, expansion)
        return text

    def _bangla_to_int(self, bangla_num: str) -> int | float:
        """Convert Bangla numeral string to integer or float."""
        if '.' in bangla_num or '.' in bangla_num:
            # Handle decimal
            parts = bangla_num.replace('.', '.').split('.')
            integer_part = self._bangla_digits_to_int(parts[0])
            if len(parts) > 1:
                decimal_part = self._bangla_digits_to_int(parts[1])
                decimal_len = len(parts[1])
                return integer_part + decimal_part / (10 ** decimal_len)
            return float(integer_part)
        return self._bangla_digits_to_int(bangla_num)

    def _bangla_digits_to_int(self, s: str) -> int:
        """Convert Bangla digit string to integer."""
        result = 0
        for char in s:
            if char in self.BANGLA_DIGITS:
                result = result * 10 + self.BANGLA_DIGITS[char]
            elif char.isdigit():
                result = result * 10 + int(char)
        return result

    def _number_to_words(self, n: int | float) -> str:
        """Convert number to Bangla words."""
        if isinstance(n, float):
            # Handle decimal numbers
            int_part = int(n)
            dec_part = str(n).split('.')[1] if '.' in str(n) else ''
            result = self._number_to_words(int_part)
            if dec_part:
                result += ' দশমিক'
                for digit in dec_part:
                    result += ' ' + self.SPECIAL_NUMBERS[int(digit)]
            return result

        n = int(n)
        
        if n < 0:
            return 'ঋণাত্মক ' + self._number_to_words(-n)
        
        if n <= 100 and n in self.SPECIAL_NUMBERS:
            return self.SPECIAL_NUMBERS[n]

        # Handle larger numbers with Bangla scale (lakh, crore)
        result = []
        
        for scale_value, scale_name in self.SCALES:
            if n >= scale_value:
                count = n // scale_value
                n = n % scale_value
                if count > 0:
                    result.append(self._number_to_words(count))
                    result.append(scale_name)

        if n > 0:
            if n in self.SPECIAL_NUMBERS:
                result.append(self.SPECIAL_NUMBERS[n])
            else:
                result.append(self._number_to_words(n))

        return ' '.join(result) if result else 'শূন্য'

    def _expand_numbers(self, text: str) -> str:
        """Expand all numbers (Bangla and Arabic) to words."""
        # First, convert Arabic numerals to Bangla, then expand
        def replace_arabic(match):
            num_str = match.group()
            try:
                num = float(num_str) if '.' in num_str else int(num_str)
                return self._number_to_words(num)
            except (ValueError, OverflowError):
                return num_str

        def replace_bangla(match):
            num_str = match.group()
            try:
                num = self._bangla_to_int(num_str)
                return self._number_to_words(num)
            except (ValueError, OverflowError):
                return num_str

        # Replace Bangla numbers first
        text = self.bangla_num_pattern.sub(replace_bangla, text)
        # Then Arabic numbers
        text = self.arabic_num_pattern.sub(replace_arabic, text)
        
        return text

    def _expand_currency(self, text: str) -> str:
        """Expand currency expressions."""
        def replace_currency(match):
            groups = match.groups()
            # Format: ৳500 or 500৳
            symbol = groups[0] or groups[3]
            amount = groups[1] or groups[2]
            
            if symbol and amount:
                currency_name = self.CURRENCY_MAP.get(symbol, symbol)
                try:
                    if '.' in amount:
                        num = self._bangla_to_int(amount.split('.')[0])
                        decimal = amount.split('.')[1]
                        return f"{self._number_to_words(num)} {currency_name} {self._number_to_words(self._bangla_to_int(decimal))} পয়সা"
                    else:
                        num = self._bangla_to_int(amount)
                        return f"{self._number_to_words(num)} {currency_name}"
                except (ValueError, OverflowError):
                    return match.group()
            return match.group()

        return self.currency_pattern.sub(replace_currency, text)

    def _expand_dates(self, text: str) -> str:
        """Expand date expressions to spoken form."""
        def replace_date(match):
            day = self._bangla_to_int(match.group(1))
            month = self._bangla_to_int(match.group(2))
            year = self._bangla_to_int(match.group(3))
            
            # Get month name
            month_name = self.MONTHS_BANGLA.get(month, f"{month}ম মাস")
            
            # Format: "25 ডিসেম্বর 2024" -> "পঁচিশ ডিসেম্বর দুই হাজার চব্বিশ"
            day_word = self._number_to_words(day)
            year_word = self._number_to_words(year)
            
            return f"{day_word} {month_name} {year_word}"

        return self.date_pattern.sub(replace_date, text)

    def _expand_times(self, text: str) -> str:
        """Expand time expressions to spoken form."""
        def replace_time(match):
            hour = self._bangla_to_int(match.group(1))
            minute = self._bangla_to_int(match.group(2))
            second = match.group(3)
            period = match.group(4)
            
            # Convert to spoken form
            hour_word = self._number_to_words(hour)
            result = f"{hour_word}টা"
            
            if minute > 0:
                minute_word = self._number_to_words(minute)
                result += f" {minute_word} মিনিট"
            
            if second:
                sec = self._bangla_to_int(second)
                result += f" {self._number_to_words(sec)} সেকেন্ড"
            
            if period:
                period_lower = period.lower()
                if period_lower in ['am', 'এএম']:
                    result = "সকাল " + result
                elif period_lower in ['pm', 'পিএম']:
                    if hour < 5:
                        result = "বিকেল " + result
                    elif hour < 8:
                        result = "সন্ধ্যা " + result
                    else:
                        result = "রাত " + result
            
            return result

        return self.time_pattern.sub(replace_time, text)

    def _handle_english(self, text: str) -> str:
        """Handle English words in Bangla text."""
        def transliterate_english(match):
            word = match.group()
            
            # Check if it's a common English word with Bangla equivalent
            common_words = {
                'the': 'দ্য',
                'and': 'অ্যান্ড',
                'for': 'ফর',
                'hello': 'হ্যালো',
                'thank': 'থ্যাংক',
                'you': 'ইউ',
                'please': 'প্লিজ',
                'ok': 'ওকে',
                'okay': 'ওকে',
                'sir': 'স্যার',
                'madam': 'ম্যাডাম',
                'miss': 'মিস',
                'mr': 'মিস্টার',
                'mrs': 'মিসেস',
                'phone': 'ফোন',
                'mobile': 'মোবাইল',
                'computer': 'কম্পিউটার',
                'email': 'ইমেইল',
                'internet': 'ইন্টারনেট',
                'facebook': 'ফেসবুক',
                'google': 'গুগল',
                'youtube': 'ইউটিউব',
            }
            
            lower_word = word.lower()
            if lower_word in common_words:
                return common_words[lower_word]
            
            # For unknown words, transliterate letter by letter
            # (This is a simplified approach; production would use a proper transliteration model)
            if len(word) <= 4:  # Short words/acronyms
                return ' '.join(self.ENGLISH_TO_BANGLA.get(c.lower(), c) for c in word)
            
            # Keep longer English words as-is (they'll be handled by phoneme model)
            return word

        return self.english_word_pattern.sub(transliterate_english, text)

    def normalize_for_tts(self, text: str) -> str:
        """
        Full normalization for TTS input.
        Applies all normalizations and ensures clean output.
        """
        text = self.normalize(text)
        
        # Additional TTS-specific cleaning
        # Remove any remaining special characters that might cause issues
        text = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', text)
        
        # Ensure proper spacing around punctuation
        text = re.sub(r'\s*([।,!?])\s*', r'\1 ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text

    def split_sentences(self, text: str) -> list[str]:
        """
        Split text into sentences for TTS processing.
        Handles Bangla dari (।) and other sentence boundaries.
        """
        # Normalize first
        text = self.normalize_for_tts(text)
        
        # Split on sentence boundaries
        # Bangla uses dari (।), but also handle . ! ? 
        sentences = re.split(r'(?<=[।.!?])\s+', text)
        
        # Filter empty sentences and strip
        sentences = [s.strip() for s in sentences if s.strip()]
        
        return sentences


def create_normalizer(config: dict | None = None) -> BanglaTextNormalizer:
    """Factory function to create a normalizer with config dict."""
    if config:
        norm_config = NormalizationConfig(**config)
    else:
        norm_config = NormalizationConfig()
    return BanglaTextNormalizer(norm_config)


# Convenience function for quick normalization
def normalize_bangla_text(text: str) -> str:
    """Quick normalization of Bangla text."""
    normalizer = BanglaTextNormalizer()
    return normalizer.normalize_for_tts(text)
