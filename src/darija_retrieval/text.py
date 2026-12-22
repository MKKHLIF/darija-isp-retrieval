"""Text cleaning, light Arabic normalization, and lexical tokenization.

Design principles (aligned with project specifications, Section 4C):
1. Never strip digits blindly: in Tunisian Arabizi, digits like 2, 3, 5, 7, 8, 9
   represent Arabic consonants (e.g. "3andi", "7all", "9as").
2. Keep Arabic normalization light so we merge spelling noise (alef forms,
   tatweel, optional diacritics) without destroying word meaning.
3. Keep French accents intact for pretrained neural models; only fold accents
   when explicitly requested for lexical BM25 matching (e.g. "reseau" -> "réseau").
4. Pretrained transformers always receive clean text and use their own tokenizer.
"""

from __future__ import annotations

import re
import unicodedata

# Arabic diacritics (tashkeel), Quranic annotations, and tatweel (kashida).
_ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")

# Light Arabic letter unifications commonly used in Arabic information retrieval.
_ARABIC_CHAR_MAP = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ؤ": "و",
        "ئ": "ي",
    }
)

_WHITESPACE_RE = re.compile(r"\s+")
_ARABIC_LETTER_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]")
# Matches digits used as consonants next to Latin letters (e.g. 3andi, n7eb, wa9t).
_ARABIZI_DIGIT_WORD_RE = re.compile(r"\b(?:[a-zA-Z]+[2356789][a-zA-Z0-9]*|[2356789][a-zA-Z]+[a-zA-Z0-9]*)\b")

# Token pattern for BM25: keeps Latin+digit words (Arabizi & terms like 4g/adsl2),
# Arabic words, and standalone numbers. Punctuation separates tokens.
_BM25_TOKEN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+|[\u0600-\u06FF]+")


def clean_whitespace(text: str) -> str:
    """Normalize Unicode compatibility forms and collapse repeated whitespace."""
    if not text:
        return ""
    # NFKC turns broken HTML presentation forms into standard characters
    # while leaving regular Arabic letters and ASCII digits untouched.
    cleaned = unicodedata.normalize("NFKC", text)
    # Remove invisible zero-width characters common on web pages.
    cleaned = cleaned.replace("\u200b", "").replace("\ufeff", "").replace("\u00a0", " ")
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def normalize_arabic_light(text: str, normalize_ta_marbuta: bool = False) -> str:
    """Apply light Arabic normalization while preserving Arabizi digits and French.

    Args:
        text: Input string (may mix Arabic, French, and Arabizi).
        normalize_ta_marbuta: If True, maps 'ة' -> 'ه'. Helpful for lexical BM25
            matching, but left False by default for neural encoders so we do not
            alter the spelling their pretrained tokenizers expect.
    """
    text = _ARABIC_DIACRITICS_RE.sub("", text)
    text = text.translate(_ARABIC_CHAR_MAP)
    if normalize_ta_marbuta:
        text = text.replace("ة", "ه")
    return text


def fold_latin_accents(text: str) -> str:
    """Remove accents from Latin characters only (keeps Arabic letters intact).

    Used strictly for lexical matching (BM25) so queries typed without accents
    (e.g. 'reseau', 'deconnexion') match accented French FAQ articles.
    """
    output_chars: list[str] = []
    for char in text:
        # Leave Arabic and non-Latin scripts completely untouched.
        if "\u0600" <= char <= "\u06ff":
            output_chars.append(char)
            continue
        decomposed = unicodedata.normalize("NFD", char)
        stripped = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
        output_chars.append(stripped)
    return "".join(output_chars)


def prepare_text_for_model(text: str, normalize_arabic: bool = True) -> str:
    """Prepare clean text for pretrained multilingual transformers.

    We intentionally avoid aggressive lowercasing, accent stripping, stop-word
    removal, or digit stripping: pretrained tokenizers (E5, BGE-M3) already handle
    casing and subwords, and Arabizi digits carry consonant meaning.
    """
    cleaned = clean_whitespace(text)
    if normalize_arabic:
        cleaned = normalize_arabic_light(cleaned, normalize_ta_marbuta=False)
    return cleaned


def tokenize_for_bm25(
    text: str,
    normalize_arabic: bool = True,
    fold_accents: bool = True,
    normalize_ta_marbuta: bool = True,
) -> list[str]:
    """Tokenize text into clean lexical terms for BM25 indexing and search.

    Why we keep digits and skip stop-word removal:
    - Arabizi digits (2, 3, 5, 7, 8, 9) act as consonants inside words.
    - Technical tokens like '4g', '5g', 'adsl2', 'wi-fi' depend on digits.
    - Short words like 'ma', 'pas', 'mouch' express negation in customer queries.
    """
    prepared = clean_whitespace(text)
    if normalize_arabic:
        prepared = normalize_arabic_light(prepared, normalize_ta_marbuta=normalize_ta_marbuta)
    if fold_accents:
        prepared = fold_latin_accents(prepared)
    prepared = prepared.lower()
    return _BM25_TOKEN_RE.findall(prepared)


def detect_query_script(text: str) -> str:
    """Estimate the dominant script of a query: 'arabic', 'arabizi', or 'mixed'.

    This is used for exploratory data analysis and sanity-checking human labels,
    not as a substitute for the human annotator's recorded script tag.
    """
    has_arabic = bool(_ARABIC_LETTER_RE.search(text))
    has_latin = bool(_LATIN_LETTER_RE.search(text))

    if has_arabic and has_latin:
        return "mixed"
    if has_arabic:
        return "arabic"
    if _ARABIZI_DIGIT_WORD_RE.search(text):
        return "arabizi"
    return "arabizi" if has_latin else "unknown"
