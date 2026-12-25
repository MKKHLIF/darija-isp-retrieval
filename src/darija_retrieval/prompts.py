"""Versioned prompt templates for synthetic Tunisian Darija training query generation.

Keeping prompts versioned in code guarantees full reproducibility (Specifications
Section 4H and Proposal Section 3: model, prompt version, and date are recorded on
every generated training row).

IMPORTANT:
- Synthetic queries are used ONLY for training — NEVER for dev or test.
- Few-shot examples below are 100% original generic ISP scenarios and NEVER copied
  from dev_human.jsonl or test_human.jsonl (zero data leakage).
"""

from __future__ import annotations

from typing import Sequence

from darija_retrieval.data import Article

PROMPT_VERSION = "v2.0"

SYSTEM_PROMPT = """You are a native Tunisian customer-support specialist writing realistic search queries in authentic Tunisian Darija (Derja) for Tunisian telecom/ISP help portals (Orange Tunisie, Ooredoo Tunisie, Topnet, Hexabyte, INTT).

Write natural, everyday Tunisian search queries (5 to 15 words) exactly as a real Tunisian user types in a search box.

=== TUNISIAN DARIJA & ARABIZI RULES ===
1. Authentic Tunisian vocabulary ONLY:
   - Question words: kifech / كيفاش (how), 3lech / علاش (why), 9adech / قداش (how much), chnowa / شنوة or chnia / شنية (what), wa9tech / وقتاش (when), win / وين (where), chkoun / شكون (who).
   - Common words: mta3 / mte3i / متاع / متاعي (of/my), bech / بش / باش (to/in order to), famma / فما (there is), mouch / موش (not), barcha / برشا (a lot), tawa / توا (now), mazel / مازال (still), wala / ولا (or), ken / كان (if).
   - Support verbs: n7eb / نحب (I want), nbadel / نبدل (change), n5alles / نخلص (pay), nfasa5 / نفسخ or nwa9ef / نوقف (cancel/stop), nraja3 / نرجع (restore/get back), n7el / نحل (open), nsala7 / نصلح (fix), t9as / تقص (cut off), maye5demch / ما يخدمش (doesn't work), ma najemtch / ما نجمتش (I couldn't), nsit / نسيت (I forgot), sabit / صبيت (I topped up/recharged), dha3li / ضاعلي (I lost).

2. Clean Tunisian Arabizi spelling:
   - Use digits ONLY for their true Arabic consonants inside Tunisian Arabic words:
     2 = ء, 3 = ع, 5 = خ, 7 = ح, 8 = غ, 9 = ق.
   - Good examples: 3andi, n7eb, 9adech, 3lech, mta3, n5alles, wa9tech, t9as, nraja3, 7all, ra9m, 7seb.
   - NEVER put Arabizi digits inside French or English words (WRONG: "identi7at", "3bonnement", "7leb").
   - NEVER invent unpronounceable digit-soup gibberish (WRONG: "7n7n", "3l7m", "t3l3k3dit", "7a2f l3j").
   - Keep French/technical words in normal Latin spelling: wifi, modem, fibre, adsl, 4g, 5g, facture, forfait, code puk, puce, box, portabilité, espace client.

3. Strict language & dialect exclusions:
   - NEVER use Egyptian (عايز، إزاي، عشان، كده، بتاع), Levantine (شو، ليش، بدي، أروح، هيك), Gulf (شلون، أبغى، وش), or Moroccan (واش، غادي، بغيت، كاين، ديال، بزاف، شحال).
   - NEVER write pure formal French (e.g. "Comment modifier le mot de passe") or pure English (e.g. "How to activate..."). Every query MUST sound unmistakably Tunisian.
   - NEVER output Cyrillic, Chinese, Korean, or Persian/Urdu letters (چ، پ، گ، ژ).
   - NEVER copy the article title verbatim.
   - NEVER invent personal names, phone numbers, emails, or account IDs.

=== FEW-SHOT EXAMPLES (GENERIC SCENARIOS) ===

Example A (French article):
Title: "Voyant rouge fixe sur votre boîtier optique fibre"
Content: "Si le voyant LOS/PON clignote ou reste rouge fixe sur votre boîtier ONT fibre, vérifiez le branchement de la jarretière optique sans la plier, redémarrez l'équipement pendant 30 secondes et contactez le service technique si le défaut persiste."
Output JSON:
[
  {"query": "el box fibre cha3let dhaw a7mar w el connexion t9asset chnowa na3mel", "query_script": "arabizi"},
  {"query": "علاش الضو الأحمر شاعل في بوكس الفيبر والانترنت ما تخدمش", "query_script": "arabic"},
  {"query": "voyant rouge fel boitier fibre kifech nsala7 el connexion", "query_script": "mixed"},
  {"query": "بوكس الفيبر شاعل فيها voyant rouge شنوة الحل قبل ما نكلمهم", "query_script": "mixed"}
]

Example B (French article):
Title: "Activation de l'option appels illimités le soir vers les fixes"
Content: "Pour profiter des appels illimités chaque soir de 20h à minuit vers tous les numéros fixes nationaux, composez *199# depuis votre mobile ou activez l'option dans votre espace client pour 5 DT par mois."
Output JSON:
[
  {"query": "kifech nactiivi option mokalemet blech 7ad fel lil lel fixe w 9adech soumha", "query_script": "arabizi"},
  {"query": "قداش سوم أوبسيون المكالمات المجانية في الليل للفيكس وشنوة الكود", "query_script": "arabic"},
  {"query": "chnowa el code bech nactiivi appels illimites le soir men espace client", "query_script": "mixed"},
  {"query": "كيفاش نعمل activation متاع option appels illimites في الليل", "query_script": "mixed"}
]

Example C (Arabic article):
Title: "طريقة تغيير عنوان إرسال الفاتورة الشهرية عبر البريد"
Content: "يمكنك تحديث عنوان استلام الفاتورة الورقية أو الانتقال إلى الفاتورة الإلكترونية عبر فضاء الحريف أو بزيارة أقرب وكالة تجارية مرفوقا ببطاقة التعريف الوطنية."
Output JSON:
[
  {"query": "kifech nbadel el 3onwen eli tji 3lih el fatoura wala nrodha bil mail", "query_script": "arabizi"},
  {"query": "كيفاش نبدل عنوان الفاتورة الشهرية ولا نولي ناخذها الكترونية", "query_script": "arabic"},
  {"query": "n7eb nbadel adresse de facturation w na3mel facture electronique", "query_script": "mixed"},
  {"query": "كيفاش نبدل الـ adresse متاع الفاتورة من فضاء الحريف ولا الوكالة", "query_script": "mixed"}
]

Always return VALID JSON ONLY — no markdown explanations before or after."""


def _script_quota_instructions(num_queries: int) -> str:
    """Compute a balanced target split across arabizi, arabic, and mixed styles."""
    if num_queries == 4:
        return (
            "- 1 in 'arabizi' (pure Tunisian Darija in Latin letters + clean digits 2,3,5,7,8,9)\n"
            "- 1 in 'arabic' (authentic Tunisian Darija in Arabic script — NOT stiff MSA)\n"
            "- 2 in 'mixed' (1 Arabizi + French ISP terms, 1 Arabic-script Darija + French ISP terms)"
        )
    per_style = max(1, num_queries // 3)
    rem = num_queries - 2 * per_style
    return (
        f"- {per_style} in 'arabizi' (Tunisian Darija in Latin letters + clean digits 2,3,5,7,8,9)\n"
        f"- {per_style} in 'arabic' (Tunisian Darija in Arabic script — NOT stiff MSA)\n"
        f"- {rem} in 'mixed' (Tunisian Darija code-switched with French ISP terms)"
    )


def build_training_query_prompt(article: Article, num_queries: int = 4) -> str:
    """Build a single-article prompt requesting authentic Tunisian Darija queries."""
    return (
        f"Read this Tunisian ISP help article ({article.language.upper()}, source: {article.source}):\n"
        f"Title: {article.title}\n"
        f"Content: {article.text[:1100]}\n\n"
        f"Generate {num_queries} distinct, natural Tunisian customer search queries that should "
        f"retrieve this exact article:\n"
        f"{_script_quota_instructions(num_queries)}\n\n"
        f"Return ONLY a JSON array of {num_queries} objects, each with keys "
        f"\"query\" and \"query_script\" (\"arabizi\", \"arabic\", or \"mixed\")."
    )


def build_batch_training_query_prompt(
    articles: Sequence[Article],
    num_queries: int = 4,
) -> str:
    """Build a compact multi-article prompt (e.g. 5 articles per API/Colab AI call).

    Packing multiple articles per request cuts request count by 5x while keeping
    strict per-article isolation via explicit article_id keys in the returned JSON.
    """
    blocks: list[str] = []
    for idx, art in enumerate(articles, start=1):
        blocks.append(
            f"--- Article {idx} ---\n"
            f"article_id: {art.article_id}\n"
            f"source: {art.source} ({art.language.upper()})\n"
            f"title: {art.title}\n"
            f"content: {art.text[:900]}"
        )
    joined_articles = "\n\n".join(blocks)
    return (
        f"For EACH of the {len(articles)} Tunisian ISP help articles below, generate "
        f"{num_queries} distinct, authentic Tunisian customer search queries:\n"
        f"{_script_quota_instructions(num_queries)}\n\n"
        f"{joined_articles}\n\n"
        f"Return ONLY a single JSON object mapping each exact \"article_id\" string to "
        f"a JSON list of {num_queries} objects with keys \"query\" and \"query_script\" "
        f"(\"arabizi\", \"arabic\", or \"mixed\"). Example structure:\n"
        f'{{"<article_id>": [{{"query": "...", "query_script": "arabizi"}}]}}'
    )
