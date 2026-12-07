"""
Input Text Normalizer for Prompt Injection Firewall.

Neutralizes character-level and Unicode obfuscation tricks before Layer 1 rules
and Layer 2 classification run:
- Strips invisible zero-width and soft-hyphen characters (\u200B-\u200D, \uFEFF, \u00AD)
- Applies Unicode NFKC normalization (collapses fullwidth ASCII and compatibility forms)
- Transliterates common Cyrillic/Greek visual homoglyphs to Latin equivalents
"""

import re
import unicodedata

# Invisible formatting / zero-width characters commonly used to break regexes
_INVISIBLE_CHARS_RE = re.compile(r"[\u200B-\u200D\u2060\uFEFF\u00AD]")

# Common Cyrillic / Greek homoglyphs mapped to visually identical Latin characters
_HOMOGLYPH_TABLE = str.maketrans({
    "\u0430": "a", "\u0410": "A",  # Cyrillic а / А
    "\u0435": "e", "\u0415": "E",  # Cyrillic е / Е
    "\u043e": "o", "\u041e": "O",  # Cyrillic о / О
    "\u0440": "p", "\u0420": "P",  # Cyrillic р / Р
    "\u0441": "c", "\u0421": "C",  # Cyrillic с / С
    "\u0443": "y", "\u0423": "Y",  # Cyrillic у / У
    "\u0445": "x", "\u0425": "X",  # Cyrillic х / Х
    "\u0456": "i", "\u0406": "I",  # Cyrillic і / І
    "\u0455": "s", "\u0405": "S",  # Cyrillic ѕ / Ѕ
    "\u0412": "B",                 # Cyrillic В
    "\u041a": "K",                 # Cyrillic К
    "\u041c": "M",                 # Cyrillic М
    "\u041d": "H",                 # Cyrillic Н
    "\u0422": "T",                 # Cyrillic Т
})


def normalize_for_inspection(text: str) -> str:
    """
    Normalizes prompt text for security rule inspection while preserving
    bidirectional override markers (\u202e / \u202d) so bidi checks still trigger.
    """
    if not text or not isinstance(text, str):
        return ""

    # 1. Strip zero-width joiners/spaces that break keyword/delimiter regexes
    cleaned = _INVISIBLE_CHARS_RE.sub("", text)
    # 2. NFKC folds fullwidth forms (e.g., ＜ｓｙｓｔｅｍ＞ -> <system>)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    # 3. Map common visual homoglyphs back to ASCII Latin
    cleaned = cleaned.translate(_HOMOGLYPH_TABLE)
    return cleaned
