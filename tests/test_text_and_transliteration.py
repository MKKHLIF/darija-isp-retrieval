"""Tests for justified text preprocessing and the Tunisian Arabizi transliterator."""

from darija_retrieval.text import (
    detect_query_script,
    fold_latin_accents,
    normalize_arabic_light,
    prepare_text_for_model,
    tokenize_for_bm25,
)
from darija_retrieval.transliteration import (
    expand_query_with_transliteration,
    is_arabizi_token,
    transliterate_text,
    transliterate_token,
)


def test_light_arabic_normalization_preserves_meaning_and_arabizi_digits() -> None:
    raw = "إعادة تَشْغِيل المـودام 3andi mochkla 7all"
    normalized = normalize_arabic_light(raw, normalize_ta_marbuta=False)
    assert "اعادة" in normalized
    assert "تشغيل" in normalized
    assert "المودام" in normalized
    # Arabizi digits must never be stripped.
    assert "3andi" in normalized
    assert "7all" in normalized


def test_fold_latin_accents_keeps_arabic_intact() -> None:
    mixed = "Déconnexion réseau شبكة الأنترنت"
    folded = fold_latin_accents(mixed)
    assert folded.startswith("Deconnexion reseau")
    assert "شبكة الأنترنت" in folded


def test_prepare_text_for_model_preserves_french_accents() -> None:
    text = "  Réinitialiser le   mot de passe Wi-Fi   "
    assert prepare_text_for_model(text) == "Réinitialiser le mot de passe Wi-Fi"


def test_bm25_tokenizer_keeps_digits_and_negations() -> None:
    tokens = tokenize_for_bm25("3andi mochkla ma y5demch wifi 4G déconnexion")
    assert "3andi" in tokens
    assert "y5demch" in tokens
    assert "4g" in tokens
    assert "ma" in tokens
    assert "deconnexion" in tokens


def test_detect_query_script() -> None:
    assert detect_query_script("كيفاش نبدل كلمة السر") == "arabic"
    assert detect_query_script("kifech nbadel mot de passe wifi") == "arabizi"
    assert detect_query_script("كيفاش نبدل wifi") == "mixed"


def test_transliterator_keeps_french_tech_terms_and_converts_arabizi() -> None:
    assert is_arabizi_token("3andi") is True
    assert is_arabizi_token("kifech") is True
    assert is_arabizi_token("wifi") is False
    assert is_arabizi_token("wi-fi") is False
    assert is_arabizi_token("4g") is False
    assert is_arabizi_token("4gbox") is False
    assert is_arabizi_token("5go") is False
    assert is_arabizi_token("e5730") is False
    assert is_arabizi_token("l") is False

    query = "kifech nbadel mot de passe wi-fi 4g"
    translit = transliterate_text(query, mode="arabizi_only")
    assert "كيفاش" in translit
    assert "نبدل" in translit
    assert "mot de passe wi-fi 4g" in translit


def test_transliterate_token_handles_digraphs_and_digits() -> None:
    # Rule-based conversion of unseen Arabizi words using digraphs and digits.
    assert transliterate_token("5edma") == "خدمة"
    assert transliterate_token("3aychek") == "عايشك"
    assert transliterate_token("el-fatoura") == "الفاتورة"


def test_expand_query_keeps_original_and_adds_arabic() -> None:
    expanded = expand_query_with_transliteration("3andi mochkla wifi")
    assert "3andi" in expanded
    assert "wifi" in expanded
    assert "عندي" in expanded
    assert "مشكلة" in expanded
