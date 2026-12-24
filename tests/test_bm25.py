"""Tests verifying our from-scratch Okapi BM25 matches rank-bm25 numerically."""

import numpy as np
from rank_bm25 import BM25Okapi

from darija_retrieval.bm25 import BM25Retriever, OkapiBM25
from darija_retrieval.text import tokenize_for_bm25


def test_custom_bm25_matches_rank_bm25_library_exactly() -> None:
    documents = [
        "Comment changer le mot de passe Wi-Fi sur votre modem Topnet ADSL.",
        "Payer votre facture internet en ligne via l'espace client GlobalNet.",
        "مشكلة انقطاع الانترنت وضعف سرعة الخط المنزلي وكيفية الحل.",
        "Procédure de résiliation d'un abonnement fibre optique ou ADSL.",
        "تغيير كلمة السر لشبكة الواي فاي على جهاز المودم بسهولة.",
        "Configuration DNS et réinitialisation du routeur en cas de panne réseau.",
    ]
    tokenized_docs = [tokenize_for_bm25(doc) for doc in documents]

    custom_index = OkapiBM25(tokenized_docs, k1=1.5, b=0.75)
    library_index = BM25Okapi(tokenized_docs, k1=1.5, b=0.75)

    test_queries = [
        "mot de passe wifi modem",
        "facture paiement client",
        "مشكلة سرعة الخط",
        "panne reseau routeur",
        "token_not_in_corpus_xyz",
    ]

    for query in test_queries:
        q_tokens = tokenize_for_bm25(query)
        custom_scores = custom_index.score_all(q_tokens)
        lib_scores = library_index.get_scores(q_tokens)
        assert np.allclose(custom_scores, lib_scores, atol=1e-10), (
            f"Mismatch on query {query!r}: custom={custom_scores}, lib={lib_scores}"
        )


def test_bm25_transliteration_helps_arabizi_match_arabic_article() -> None:
    article_ids = ["art_fr_wifi", "art_ar_bill", "art_ar_problem"]
    article_texts = [
        "Changer le mot de passe Wi-Fi du routeur.",
        "كيفية خلاص الفاتورة الشهرية عبر الانترنت ورقم الاشتراك.",
        "عندي مشكلة في خط الانترنت وضعف سرعة الاتصال.",
    ]

    raw_bm25 = BM25Retriever(article_ids, article_texts, query_mode="raw")
    translit_bm25 = BM25Retriever(article_ids, article_texts, query_mode="transliterate")

    query = "3andi mochkla 5at sor3a"
    raw_top = raw_bm25.search(query, top_k=3)
    translit_top = translit_bm25.search(query, top_k=3)

    # Raw BM25 gets zero lexical overlap with Arabic script; transliterated BM25 finds it #1.
    assert raw_top[0].score == 0.0
    assert translit_top[0].article_id == "art_ar_problem"
    assert translit_top[0].score > 0.0
