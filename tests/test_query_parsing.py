"""Tests for JSON parsing, Tunisian quality validation, and script labeling."""

from collections import Counter
from pathlib import Path

from darija_retrieval.data import Article, load_queries
from darija_retrieval.query_parsing import (
    extract_json_array,
    infer_query_script,
    parse_batch_generated_queries,
    parse_generated_queries,
    validate_tunisian_query,
)


def test_extract_json_array_handles_markdown_fences_and_chatter() -> None:
    noisy_output = """
    Voici les requêtes générées :
    ```json
    [
      {"query": "kifech nbadel mot de passe wifi", "query_script": "mixed"},
      {"query": "كيفاش نبدل كلمة السر متاع الويفي", "query_script": "arabic"}
    ]
    ```
    Bon courage !
    """
    items = extract_json_array(noisy_output)
    assert len(items) == 2
    assert items[0]["query_script"] == "mixed"


def test_parse_generated_queries_filters_verbatim_titles_and_duplicates() -> None:
    raw = """
    [
      {"query": "Comment changer mon mot de passe Wi-Fi ?", "query_script": "mixed"},
      {"query": "kifech nbadel code el wifi mta3i", "query_script": "arabish"},
      {"query": "kifech nbadel code el wifi mta3i", "query_script": "arabizi"},
      {"query": "wifi", "query_script": "mixed"},
      {"query": "كيفاش نبدل مودباس الويفي في المودام", "query_script": "arabic"}
    ]
    """
    counts: Counter[str] = Counter()
    parsed = parse_generated_queries(
        raw_output=raw,
        article_id="topnet_fr_001",
        article_title="Comment changer mon mot de passe Wi-Fi ?",
        model_id="google/gemini-2.5-flash",
        prompt_version="v2.0",
        generated_at="2026-12-28T16:00:00Z",
        seed=42,
        temperature=0.45,
        rejection_counts=counts,
    )
    # Verbatim title, exact duplicate, and 1-word 'wifi' must all be dropped -> 2 clean queries remain.
    assert len(parsed) == 2
    assert parsed[0].origin == "llm_synthetic"
    assert parsed[0].query_script == "arabizi"
    assert parsed[0].generation_metadata["prompt_version"] == "v2.0"
    assert parsed[1].query_script == "arabic"


def test_quality_gate_rejects_real_qwen7b_gibberish_and_non_tunisian_samples() -> None:
    bad_samples = [
        # Digit-soup gibberish
        ("3liha 3la identi7at 7n7n connexion internet", "arabizi_digit_soup"),
        ("3l7m bch boutik ooredoo 7f7r t3sm3l l7mla fexi jdid", "arabizi_digit_soup"),
        ("7a2f l3j 3la ch37al l7et3b b4g3l ma box 4G", "arabizi_digit_soup"),
        ("7o7r t3slm t3lj 3l 3t7y 3l 7il7a mn 3la 3lm 7i7my", "arabizi_digit_soup"),
        ("3nn7l 3ddi 7id7i 3ddi puk", "arabizi_digit_soup"),
        # Foreign scripts (Cyrillic, Persian, CJK)
        ("ديجعرا فاتورة كي ناتكонтакتكم", "foreign_script"),
        ("رچايف 10 ديناير برا إنترنت لادير", "foreign_script"),
        ("号码 客户服务 Topnet Mobile", "foreign_script"),
        # Broken intra-word script gluing
        ("أوoredoo نصيحة ضبط الاتصال", "intra_word_script_mix"),
        ("ما عندو كود رشarge بطا إدينا", "intra_word_script_mix"),
        ("كيف أت7وك كودي PUK", "intra_word_script_mix"),
        # Non-Tunisian dialects (Egyptian, Levantine, Moroccan)
        ("هاد الشغل ليش لازم أروح لبوبتشة الأورنج", "non_tunisian_dialect"),
        ("أنا عايز رابط الفضاء الشخصي", "non_tunisian_dialect"),
        ("ديبيت مش موافق شو الحل", "non_tunisian_dialect"),
        ("لا جيتلي هاتين وش الإنترنت كاين حسن", "non_tunisian_dialect"),
        ("ابونمنت الخدمة اللوجستية غادي يعبيش", "non_tunisian_dialect"),
        # Pure English & pure formal French
        ("how to turn off orange portability and get back my telecom number", "pure_english"),
        ("Visit Ooredoo shop to change Flex Jdid package location", "pure_english"),
        ("comment modifier le mot de passe du fixe jdid indoor", "pure_french_no_darija"),
        ("impossible d'accéder à mon compte orange comment faire", "pure_french_no_darija"),
        ("offre fixe jdid box sans cable", "pure_french_no_darija"),
    ]
    for query, expected_reason in bad_samples:
        reason = validate_tunisian_query(query)
        assert reason == expected_reason, f"Query {query!r} got {reason!r}, expected {expected_reason!r}"


def test_quality_gate_accepts_all_genuine_human_dev_queries() -> None:
    dev_path = Path("data/queries/dev_human.jsonl")
    if not dev_path.exists():
        return
    dev_queries = load_queries(dev_path)
    rejected = [
        (q.query_id, q.query, validate_tunisian_query(q.query))
        for q in dev_queries
        if validate_tunisian_query(q.query) is not None
    ]
    assert not rejected, f"Genuine human Tunisian dev queries were falsely rejected: {rejected}"


def test_deterministic_script_inference_fixes_wrong_llm_tags() -> None:
    # Arabic text wrongly tagged 'arabizi' must become 'arabic'.
    assert infer_query_script("علاش الكلي 3g متاع أورنج وقفت على 25 جيجا", raw_hint="arabizi") == "arabic"
    # Arabic text with French technical term becomes 'mixed'.
    assert infer_query_script("كيفاش نعمل portabilité لبيس أوريدو بنفس النومرو", raw_hint="arabic") == "mixed"
    # Arabizi with multiple French phrases becomes 'mixed'.
    assert (
        infer_query_script(
            "kifech n5alles fatourti ooredoo en ligne b facture express", raw_hint="arabizi"
        )
        == "mixed"
    )
    # Standard Tunisian Arabizi stays 'arabizi'.
    assert (
        infer_query_script(
            "kifech nbadel el 3ardh mte3i fel 7seb mta3 topnet", raw_hint="arabizi"
        )
        == "arabizi"
    )


def test_parse_batch_generated_queries_handles_multi_article_json() -> None:
    articles = [
        Article(
            article_id="art_1",
            source="orange",
            url="https://example.tn/1",
            title="Voyant rouge fixe sur box fibre",
            text="Redemarrez le boitier optique.",
            language="fr",
            category="fibre",
            fetched_at="2026-12-28",
        ),
        Article(
            article_id="art_2",
            source="ooredoo",
            url="https://example.tn/2",
            title="استرجاع كود PUK",
            text="اتصل بخدمة الحرفاء.",
            language="ar",
            category="mobile",
            fetched_at="2026-12-28",
        ),
    ]
    raw = """
    ```json
    {
      "art_1": [
        {"query": "el box fibre cha3let dhaw a7mar w el connexion t9asset", "query_script": "arabizi"},
        {"query": "comment redemarrer la box fibre", "query_script": "mixed"}
      ],
      "art_2": [
        {"query": "كيفاش نرجع كود PUK متاع بيس أوريدو", "query_script": "arabizi"}
      ]
    }
    ```
    """
    counts: Counter[str] = Counter()
    by_id = parse_batch_generated_queries(
        raw_output=raw,
        articles=articles,
        model_id="google/gemini-2.5-flash",
        prompt_version="v2.0",
        generated_at="2026-12-28T18:00:00Z",
        seed=42,
        rejection_counts=counts,
    )
    assert len(by_id["art_1"]) == 1  # Pure French query filtered out
    assert counts["pure_french_no_darija"] == 1
    assert len(by_id["art_2"]) == 1
    assert by_id["art_2"][0].query_script == "arabic"  # Corrected from wrong 'arabizi' tag
