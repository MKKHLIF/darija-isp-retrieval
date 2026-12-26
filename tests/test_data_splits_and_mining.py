"""Tests for data schemas, leakage guards, held-out splits, hard-negative mining, and HTML parsing."""

from pathlib import Path

import numpy as np
import pytest

from darija_retrieval.data import Article, QueryExample, load_articles, load_queries, save_articles, save_queries
from darija_retrieval.hard_negatives import export_manual_review_csv, mine_hard_negatives
from darija_retrieval.scraper import (
    contains_customer_pii,
    extract_dimelo_support_qa,
    extract_faq_sections_from_html,
    is_private_message_stub,
)
from darija_retrieval.splits import (
    assert_human_only,
    create_held_out_article_split,
    filter_leaking_train_queries,
    split_human_queries_dev_test,
)


def _sample_articles() -> list[Article]:
    return [
        Article("a1", "Mot de passe Wi-Fi", "Comment changer votre mot de passe Wi-Fi sur le routeur.", "fr", "topnet", "https://example.tn/1"),
        Article("a2", "Mot de passe Wi-Fi box", "Comment changer votre mot de passe Wi-Fi sur la box.", "fr", "globalnet", "https://example.tn/2"),
        Article("a3", "Payer facture en ligne", "Utilisez votre carte e-dinar pour payer votre facture mensuelle.", "fr", "topnet", "https://example.tn/3"),
        Article("a4", "مشكلة سرعة الانترنت", "خطوات فحص خط الهاتف وإعادة تشغيل المودم عند بطء الانترنت.", "ar", "idaraty", "https://example.tn/4"),
        Article("a5", "إلغاء الاشتراك الشهري", "الوثائق المطلوبة لتقديم طلب فسخ عقد الانترنت في الوكالة.", "ar", "idaraty", "https://example.tn/5"),
    ]


def test_jsonl_round_trip_and_schema_validation(tmp_path: Path) -> None:
    articles = _sample_articles()
    art_path = tmp_path / "articles.jsonl"
    save_articles(art_path, articles)
    reloaded = load_articles(art_path)
    assert len(reloaded) == len(articles)

    queries = [
        QueryExample("q1", "kifech nbadel mot de passe wifi", ("a1",), "mixed", "human", "w1"),
        QueryExample("q2", "عندي مشكلة في سرعة الانترنت", ("a4",), "arabic", "human", "w2"),
    ]
    q_path = tmp_path / "queries.jsonl"
    save_queries(q_path, queries)
    reloaded_q = load_queries(q_path, valid_article_ids={a.article_id for a in articles})
    assert len(reloaded_q) == 2

    # Unknown target article_id must raise ValueError.
    with pytest.raises(ValueError, match="unknown article_id"):
        load_queries(q_path, valid_article_ids={"a1"})


def test_assert_human_only_rejects_llm_queries_in_eval() -> None:
    bad_eval = [
        QueryExample("q1", "kifech nbadel wifi", ("a1",), "mixed", "human", "w1"),
        QueryExample("q2", "kifech n5alles fatoura", ("a3",), "arabizi", "llm_synthetic", "llm"),
    ]
    with pytest.raises(ValueError, match="only human-written"):
        assert_human_only(bad_eval, split_name="test")


def test_near_duplicate_leakage_filter_catches_exact_and_spelling_variants() -> None:
    human_eval = [
        QueryExample("h1", "kifech nbadel mot de passe wifi", ("a1",), "mixed", "human"),
        QueryExample("h2", "win n5alles fatoura topnet", ("a3",), "arabizi", "human"),
    ]
    train_pool = [
        QueryExample("t1", "kifech nbadel mot de passe wifi", ("a1",), "mixed", "llm_synthetic"),  # exact leak
        QueryExample("t2", "kifach nbaddel mot de passe wifi", ("a1",), "mixed", "llm_synthetic"),  # near-dup leak
        QueryExample("t3", "chnowa awra9 fas5 abonnement adsl", ("a5",), "mixed", "llm_synthetic"),  # clean
    ]

    clean_train, dropped = filter_leaking_train_queries(train_pool, human_eval, similarity_threshold=0.75)
    assert [q.query_id for q in clean_train] == ["t3"]
    assert {m.train_query_id for m in dropped} == {"t1", "t2"}


def test_stratified_dev_test_and_held_out_article_splits() -> None:
    articles = _sample_articles()
    human_queries = [
        QueryExample("h1", "kifech nbadel wifi", ("a1",), "mixed", "human"),
        QueryExample("h2", "nbadel code wifi", ("a2",), "mixed", "human"),
        QueryExample("h3", "n5alles fatoura", ("a3",), "arabizi", "human"),
        QueryExample("h4", "9adech fatoura", ("a3",), "arabizi", "human"),
        QueryExample("h5", "الانترنت بطيئة برشا", ("a4",), "arabic", "human"),
        QueryExample("h6", "كيفاش نفسخ الاشتراك", ("a5",), "arabic", "human"),
    ]
    dev, test = split_human_queries_dev_test(human_queries, articles, dev_ratio=0.35, seed=42)
    assert len(dev) + len(test) == len(human_queries)
    assert set(q.query_id for q in dev).isdisjoint(q.query_id for q in test)

    train_queries = [
        QueryExample(f"t_{a.article_id}", f"synthetic query for {a.article_id}", (a.article_id,), "arabizi", "llm_synthetic")
        for a in articles
    ]
    bundle = create_held_out_article_split(articles, train_queries, human_queries, held_out_ratio=0.40, seed=42)
    held_out = set(bundle["held_out_article_ids"])  # type: ignore[arg-type]
    assert len(held_out) >= 1
    for q in bundle["train_queries"]:  # type: ignore[union-attr]
        assert not any(aid in held_out for aid in q.relevant_article_ids)
    for q in bundle["unseen_eval_queries"]:  # type: ignore[union-attr]
        assert any(aid in held_out for aid in q.relevant_article_ids)


def test_hard_negative_miner_filters_near_duplicate_false_negatives(tmp_path: Path) -> None:
    articles = _sample_articles()
    # Embeddings where a1 and a2 are near-duplicates (cosine = 0.96), while a3/a4/a5 are distinct.
    embs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.96, 0.28, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-0.5, 0.5, 0.7071],
        ],
        dtype=np.float32,
    )
    embs = embs / np.linalg.norm(embs, axis=1, keepdims=True)

    train_q = [QueryExample("t1", "kifech nbadel wifi", ("a1",), "mixed", "llm_synthetic")]
    rankings = {"t1": [("a1", 0.99), ("a2", 0.95), ("a3", 0.62), ("a4", 0.51)]}

    mined = mine_hard_negatives(
        train_queries=train_q,
        articles=articles,
        rankings_by_query_id=rankings,
        passage_embeddings=embs,
        num_negatives=2,
        max_embedding_similarity_to_positive=0.88,
    )
    assert len(mined) == 1
    # a2 must be skipped as a near-duplicate false negative; a3 and a4 are kept.
    assert mined[0].hard_negative_ids == ("a3", "a4")
    assert mined[0].max_pos_sim_filtered == 1

    csv_path = export_manual_review_csv(mined, articles, tmp_path / "review.csv", sample_size=10, seed=42)
    assert csv_path.exists()
    content = csv_path.read_text(encoding="utf-8-sig")
    assert "is_false_negative" in content
    assert "a3" in content


def test_html_extractor_splits_faq_sections_and_strips_noise() -> None:
    html = """
    <html>
      <head><title>FAQ Topnet</title><script>var secret = 1;</script></head>
      <body>
        <nav>Home | Contact</nav>
        <main>
          <details>
            <summary>Comment changer mon mot de passe Wi-Fi ?</summary>
            <p>Connectez-vous à l'interface 192.168.1.1 puis ouvrez l'onglet Wireless Security pour définir un nouveau mot de passe sécurisé.</p>
          </details>
          <details>
            <summary>Comment payer ma facture en ligne ?</summary>
            <p>Accédez à votre espace client sur le portail web et choisissez le règlement par carte bancaire ou e-Dinar en quelques étapes.</p>
          </details>
        </main>
        <footer>Copyright ISP</footer>
      </body>
    </html>
    """
    extracted = extract_faq_sections_from_html(html, "https://example.tn/faq", "topnet", "fr", min_chars=40)
    assert len(extracted) == 2
    assert "var secret" not in extracted[0].full_text()
    assert "Copyright ISP" not in extracted[0].full_text()
    assert extracted[0].title == "Comment changer mon mot de passe Wi-Fi ?"


def test_dimelo_extractor_enforces_official_answers_and_drops_pii_and_dm_stubs() -> None:
    clean_html = """
    <html><body>
      <div class="question"><h1>Comment changer le mot de passe de ma box 4G ?</h1></div>
      <div class="answer"><h4>Utilisateur Random</h4><div class="body">Aucune idee desole</div></div>
      <div class="answer">
        <h4>Ooredoo Assistance</h4>
        <div class="body">Connectez-vous à l'interface 192.168.8.1 depuis votre navigateur, ouvrez Paramètres Wi-Fi puis saisissez votre nouvelle clé WPA et cliquez sur Appliquer.</div>
      </div>
    </body></html>
    """
    art, status = extract_dimelo_support_qa(
        clean_html,
        "https://assistance.ooredoo.tn/questions/123-changer-mot-de-passe-wifi-box",
        source="ooredoo",
        official_author_keywords=("ooredoo", "assistance"),
    )
    assert status == "kept_fr"
    assert art is not None
    assert art.category == "wifi_box_modem"
    assert "192.168.8.1" in art.text

    # Customer phone number in title -> MUST be dropped as PII.
    pii_html = clean_html.replace("de ma box 4G ?", "de ma box 4G ? mon numero 54 123 456")
    art_pii, status_pii = extract_dimelo_support_qa(
        pii_html,
        "https://assistance.ooredoo.tn/questions/124-wifi",
        source="ooredoo",
        official_author_keywords=("ooredoo", "assistance"),
    )
    assert art_pii is None
    assert status_pii == "pii_dropped"

    # Official hotline in answer is allowed, personal email is rejected.
    assert contains_customer_pii("Aide facturation", "Appelez le 71 111 000 pour assistance.") is False
    assert contains_customer_pii("Aide facturation", "Contactez ali.ben@gmail.com SVP.") is True

    # Generic DM stub reply -> MUST be dropped.
    dm_stub = "Bonjour, merci de nous envoyer votre numéro de téléphone en message privé pour vérifier votre dossier."
    assert is_private_message_stub(dm_stub) is True

