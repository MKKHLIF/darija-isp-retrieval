"""Parsing, quality filtering, and script labeling for synthetic LLM training queries.

Kept completely free of PyTorch/Transformers so it can be unit-tested quickly on
lightweight CPU setups.

Why strict post-generation filtering matters:
- Smaller open LLMs frequently hallucinate non-Tunisian dialects (Egyptian/Levantine/
  Moroccan), pure formal French/English, Cyrillic/CJK/Persian characters, or
  unpronounceable Arabizi "digit soup" (e.g. "7n7n", "3l7m", "t3l3k3dit").
- Training a dense retriever on noisy gibberish degrades representation quality.
- Every candidate query therefore passes `validate_tunisian_query()` before it is
  written to `train_synthetic.jsonl`, and `query_script` is assigned deterministically
  from the cleaned text rather than blindly trusting the LLM's script tag.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from darija_retrieval.data import Article, QueryExample, VALID_QUERY_SCRIPTS
from darija_retrieval.splits import normalize_for_dedup
from darija_retrieval.text import clean_whitespace, fold_latin_accents, normalize_arabic_light
from darija_retrieval.transliteration import TUNISIAN_LEXICON, _TECH_UNIT_RE

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u063A\u0641-\u064A\u0671]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿœŒ]")
_LATIN_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿœŒ0-9]+(?:[-'][A-Za-zÀ-ÖØ-öø-ÿœŒ0-9]+)*")
_ARABIC_WORD_RE = re.compile(r"[\u0621-\u064A\u0671]+")

# Characters permitted in clean Tunisian Darija / French / Arabizi queries.
# Explicitly excludes Cyrillic, CJK, Hangul, and Persian/Urdu-only letters (چ پ گ ژ ک ی).
_ALLOWED_CHAR_RE = re.compile(
    r"^[\x20-\x7EÀ-ÖØ-öø-ÿœŒ’‘«»–—€"
    r"\u060C\u061B\u061F\u0621-\u063A\u0640-\u065F\u0660-\u0669\u0670\u0671]+$"
)
_PERSIAN_URDU_RE = re.compile(r"[پچژگکیےٹڈڑںہھە]")

# Broken Arabizi digits glued inside Arabic-script words (e.g. "أت7وك", "ي7ni").
_ARABIC_INTERNAL_DIGIT_RE = re.compile(r"[\u0621-\u064A][2356789][\u0621-\u064A]")
# Purely numeric / IP / USSD codes (e.g. "*147#", "192.168.1.1", "24/24", "100%").
_CODE_OR_NUM_RE = re.compile(r"^[\*#]?\d+(?:[./:-]\d+)*[#%]?$")
# Consecutive digits inside a letter-containing token (e.g. "77am", "33ml3t", "ch37al").
_CONSECUTIVE_DIGITS_RE = re.compile(r"\d{2,}")
_ARABIZI_DIGIT_WORD_RE = re.compile(r"(?:[a-z]+[2356789][a-z0-9]*|[2356789][a-z]+[a-z0-9]*)")
# Non-Arabizi digits (0, 1, 4) embedded between letters in non-code words (e.g. "b4g3l").
_WEIRD_EMBEDDED_DIGIT_RE = re.compile(r"[a-z][014][a-z]")

# Unmistakable non-Tunisian Arabic dialect words (light-normalized Arabic).
_NON_TUNISIAN_ARABIC_WORDS: frozenset[str] = frozenset(
    {
        # Egyptian
        "عايز",
        "عاوز",
        "ازاي",
        "عشان",
        "علشان",
        "كده",
        "كدا",
        "دلوقتي",
        "بتاع",
        "بتاعي",
        "مفيش",
        "اروح",
        "بيساوي",
        "شويش",
        # Levantine / Gulf
        "ليش",
        "شو",
        "بدي",
        "هاد",
        "هيك",
        "شلون",
        "ابغي",
        "وش",
        # Moroccan / non-Tunisian Maghrebi
        "واش",
        "غادي",
        "كاين",
        "بغيت",
        "ديال",
        "بزاف",
        "اشنو",
        "فين",
        "مزيان",
        "شحال",
        "هادشي",
    }
)

_NON_TUNISIAN_LATIN_WORDS: frozenset[str] = frozenset(
    {
        "wach",
        "wash",
        "bghit",
        "ghadi",
        "kayen",
        "dyal",
        "dial",
        "bezzaf",
        "bzaf",
        "ch7al",
        "sh7al",
        "3ayez",
        "3ayz",
        "ezay",
        "3ashan",
        "3achan",
        "keda",
        "lech",
        "lesh",
        "badi",
        "baddi",
        "achnou",
        "achno",
        "mezyan",
    }
)

_PURE_ENGLISH_RE = re.compile(
    r"\b(?:how\s+to|what\s+is|what\s+are|why\s+(?:is|are|can't|no|not)|where\s+(?:is|can)|"
    r"can\s+i\s+|i\s+want\s+to|visit\s+[a-z]+\s+shop|get\s+back\s+my|turn\s+off|"
    r"my\s+account|my\s+phone|change\s+my)\b",
    re.IGNORECASE,
)

_PURE_FRENCH_START_RE = re.compile(
    r"^(?:comment\s+|pourquoi\s+|je\s+(?:veux|ne\s+peux|n'arrive|suis)|"
    r"impossible\s+d['’]|quels?\s+sont|quelles?\s+sont|qui\s+peut|est-ce\s+que|"
    r"o[uù]\s+(?:trouver|puis|est)|instructions\s+pour|tarifs?\s+(?:pour|de|du)|"
    r"prix\s+(?:de|du|des)|choix\s+du|d[eé]sabonnement\s+)",
    re.IGNORECASE,
)

# Extra Tunisian Latin/Arabizi words beyond TUNISIAN_LEXICON (excluding brand names
# like "jdid" from Ooredoo "Fixe Jdid" so pure French product queries don't slip through).
_EXTRA_TUNISIAN_LATIN_WORDS: frozenset[str] = frozenset(
    {
        "chnouwa",
        "chnou",
        "bch",
        "bercha",
        "mte3i",
        "mte3ha",
        "mte3ou",
        "mte3hom",
        "mte3na",
        "mte3ek",
        "mte3",
        "mtei",
        "fel",
        "mel",
        "bel",
        "fl",
        "wala",
        "wella",
        "ken",
        "ki",
        "eli",
        "elli",
        "mazel",
        "mazelt",
        "lazem",
        "najem",
        "najjem",
        "manajemtch",
        "manajjemtch",
        "nsit",
        "dha3li",
        "sabit",
        "sabbit",
        "nechri",
        "nchouf",
        "nwa9ef",
        "nwakef",
        "nthabet",
        "nthabbet",
        "nrekeb",
        "nrakab",
        "nrakkeb",
        "ntesti",
        "nal9a",
        "nalka",
        "ne5ou",
        "nekhou",
        "nactiivi",
        "nactivi",
        "nrodha",
        "nrod",
        "nfasa5",
        "nfasakh",
        "tounes",
        "houmti",
        "7oumti",
        "dar",
        "dari",
        "telifoun",
        "telifouni",
        "bousta",
        "ghir",
        "nafs",
        "aswem",
        "soum",
        "soumha",
        "faydet",
        "sghir",
        "sghira",
        "kdima",
        "9dima",
        "chwaya",
        "barka",
        "zeda",
        "akther",
        "kol",
        "kima",
        "yesser",
        "hadha",
        "hedha",
        "hedhi",
        "haka",
        "hakka",
        "ekher",
        "okhra",
        "fih",
        "fiha",
        "bih",
        "biha",
        "fatourti",
        "khati",
        "3and",
        "ba3d",
        "9bal",
        "blech",
        "lil",
        "cha3let",
        "dhaw",
        "a7mar",
        "5allast",
        "rja3tch",
        "yetbadel",
        "wa7dou",
        "yna7ili",
        "ysir",
        "na9el",
        "kelmet",
        "ser",
        "n9awi",
        "n7ot",
        "n9adem",
        "chekwa",
        "hay2a",
        "hay2et",
        "tora9eb",
        "n7afedh",
        "toufa",
        "n7ra9",
    }
)

_TUNISIAN_LATIN_MARKERS: frozenset[str] = (
    frozenset(TUNISIAN_LEXICON.keys()) | _EXTRA_TUNISIAN_LATIN_WORDS
) - {"l", "w", "fi", "el"}

# Short tech abbreviations and ISP brand names that do NOT turn an Arabic query into "mixed".
_TECH_AND_BRAND_ABBREVS: frozenset[str] = frozenset(
    {
        "2g",
        "3g",
        "4g",
        "5g",
        "adsl",
        "vdsl",
        "ftth",
        "lte",
        "sim",
        "esim",
        "e-sim",
        "puk",
        "pin",
        "sms",
        "mms",
        "ussd",
        "wifi",
        "wi-fi",
        "ip",
        "dns",
        "vpn",
        "lan",
        "wan",
        "tv",
        "pc",
        "hd",
        "gb",
        "go",
        "mo",
        "mb",
        "dt",
        "tnd",
        "sos",
        "id",
        "ooredoo",
        "orange",
        "topnet",
        "hexabyte",
        "intt",
        "mobiletv",
        "edinar",
        "e-dinar",
        "flybox",
        "airbox",
        "fixbox",
        "livebox",
        "forfix",
        "do",
    }
)

# Clear French ISP/customer-support content words used to recognize Arabizi+French "mixed" queries.
_FRENCH_MIXED_MARKERS: frozenset[str] = frozenset(
    {
        "facture",
        "facturation",
        "forfait",
        "abonnement",
        "resiliation",
        "couverture",
        "portabilite",
        "connexion",
        "deconnexion",
        "debit",
        "routeur",
        "modem",
        "boitier",
        "espace",
        "client",
        "compte",
        "reclamation",
        "activation",
        "desactivation",
        "configuration",
        "installation",
        "ligne",
        "express",
        "boutique",
        "mot",
        "passe",
        "service",
        "offre",
        "contrat",
        "filtre",
        "prise",
        "cable",
        "ethernet",
        "forwarding",
        "validite",
        "options",
        "option",
        "illimite",
        "illimites",
        "automatique",
        "paiement",
        "renouvellement",
        "roaming",
        "assistance",
        "numero",
        "agence",
        "garantie",
        "dossier",
        "transfert",
        "suspension",
        "coupure",
        "voyant",
        "rouge",
        "adresse",
        "electronique",
        "appels",
        "soir",
        "webmail",
        "simulateur",
        "security",
        "spyware",
        "pop",
        "recharge",
        "solde",
        "code",
        "puce",
        "internet",
        "fibre",
    }
)


def _is_clean_tech_or_code(token: str) -> bool:
    """Return True if a token is a numeric code, IP, USSD code, or ISP tech unit."""
    folded = fold_latin_accents(token).lower().strip(".,?!:;()[]\"'")
    if not folded:
        return True
    if _CODE_OR_NUM_RE.fullmatch(folded):
        return True
    if _TECH_UNIT_RE.fullmatch(folded):
        return True
    # Model codes or product specs like "iphone15", "wifi6", "64gb", "200dt", "20m".
    if re.fullmatch(r"(?:[a-z]{1,6}\d{1,4}|\d{1,4}[a-z]{1,4})", folded):
        if folded in _TECH_AND_BRAND_ABBREVS or not re.search(r"[35789]", folded):
            return True
        if re.fullmatch(r"\d+(?:g|go|gb|mo|mb|ko|m|dt|tnd|d|h|mn|min)", folded):
            return True
    return False


def validate_tunisian_query(query_text: str) -> str | None:
    """Validate that a synthetic query is clean, authentic Tunisian Darija.

    Returns:
        None if the query passes all quality gates, or a short rejection reason
        string (e.g. 'foreign_script', 'arabizi_digit_soup', 'non_tunisian_dialect',
        'pure_english', 'pure_french_no_darija') for logging and auditing.
    """
    cleaned = clean_whitespace(query_text)
    if not cleaned:
        return "empty"

    # 1. Script purity: forbid Cyrillic, CJK, Hangul, and Persian/Urdu characters.
    if _PERSIAN_URDU_RE.search(cleaned) or not _ALLOWED_CHAR_RE.fullmatch(cleaned):
        return "foreign_script"

    # 2. Reject broken intra-word script gluing (e.g. "أوoredoo", "رشarge", "أت7وك").
    for raw_tok in cleaned.split():
        has_ar = bool(_ARABIC_LETTER_RE.search(raw_tok))
        has_lat = bool(_LATIN_LETTER_RE.search(raw_tok))
        if has_ar and has_lat:
            return "intra_word_script_mix"
        if has_ar and _ARABIC_INTERNAL_DIGIT_RE.search(raw_tok):
            return "intra_word_script_mix"

    # 3. Reject non-Tunisian Arabic/Latin dialect leaks.
    norm_ar_words = set(_ARABIC_WORD_RE.findall(normalize_arabic_light(cleaned)))
    if norm_ar_words & _NON_TUNISIAN_ARABIC_WORDS:
        return "non_tunisian_dialect"

    latin_tokens = [fold_latin_accents(t).lower() for t in _LATIN_WORD_RE.findall(cleaned)]
    if set(latin_tokens) & _NON_TUNISIAN_LATIN_WORDS:
        return "non_tunisian_dialect"

    # 4. Reject Arabizi digit-soup gibberish (e.g. "7n7n", "3l7m", "t3l3k3dit", "b4g3l").
    arabizi_digit_words = 0
    multi_digit_words = 0
    for tok in latin_tokens:
        if _is_clean_tech_or_code(tok):
            continue
        has_letter = any("a" <= c <= "z" for c in tok)
        digits = [c for c in tok if c.isdigit()]
        if not (has_letter and digits):
            continue

        # Any single non-tech word with 3+ digits ("t3l3k3dit", "l3h7b7t", "3ch3t3").
        if len(digits) >= 3:
            return "arabizi_digit_soup"
        # Consecutive digits mixed with letters ("77am", "33ml3t", "ch37al").
        if _CONSECUTIVE_DIGITS_RE.search(tok):
            return "arabizi_digit_soup"
        # Non-Arabizi digits (0, 1, 4) embedded inside a word ("b4g3l", "0oredoo").
        if _WEIRD_EMBEDDED_DIGIT_RE.search(tok) or tok[0] in {"0", "1", "4"}:
            return "arabizi_digit_soup"
        # Vowelless digit-words: 2+ digits with zero vowels ("7n7n", "7f7r", "7s7f", "t7r7f", "3l7m")
        # or length >= 5 with digits and zero vowels ("l7mla", "t3sm3l", "m3t3s", "3shsh").
        has_vowel = any(c in "aeiouy" for c in tok)
        if not has_vowel and (len(digits) >= 2 or len(tok) >= 5):
            return "arabizi_digit_soup"

        arabizi_digit_words += 1
        if len(digits) >= 2:
            multi_digit_words += 1

    total_words = max(1, len(cleaned.split()))
    if multi_digit_words >= 3 or (arabizi_digit_words >= 4 and (arabizi_digit_words / total_words) > 0.65):
        return "arabizi_digit_soup"

    # 5. Reject pure English queries.
    has_arabic_script = bool(_ARABIC_LETTER_RE.search(cleaned))
    if not has_arabic_script and _PURE_ENGLISH_RE.search(cleaned):
        return "pure_english"

    # 6. If no Arabic script, require genuine Tunisian Darija markers (reject pure French).
    if not has_arabic_script:
        has_darija_marker = arabizi_digit_words > 0 or bool(set(latin_tokens) & _TUNISIAN_LATIN_MARKERS)
        if not has_darija_marker:
            return "pure_french_no_darija"
        if arabizi_digit_words == 0 and _PURE_FRENCH_START_RE.search(cleaned):
            return "pure_french_no_darija"

    return None


def infer_query_script(query_text: str, raw_hint: str | None = None) -> str:
    """Deterministically assign 'arabizi', 'arabic', or 'mixed' from cleaned query text.

    Using the actual text prevents broken LLM tags (such as Arabic-only text being
    labeled 'arabizi'). The LLM hint is used only as a tie-breaker between 'arabizi'
    and 'mixed' on all-Latin queries that include French ISP terms.
    """
    cleaned = clean_whitespace(query_text)
    hint = (raw_hint or "").strip().lower()
    has_arabic = bool(_ARABIC_LETTER_RE.search(cleaned))

    latin_tokens = [
        fold_latin_accents(tok).lower()
        for tok in _LATIN_WORD_RE.findall(cleaned)
        if any("a" <= c <= "z" for c in fold_latin_accents(tok).lower())
    ]

    if has_arabic:
        # Arabic script + non-abbreviation French/Latin word -> 'mixed' (otherwise 'arabic').
        non_abbrev_latin = [
            tok
            for tok in latin_tokens
            if tok not in _TECH_AND_BRAND_ABBREVS and not _is_clean_tech_or_code(tok)
        ]
        return "mixed" if non_abbrev_latin else "arabic"

    # All-Latin query: distinguish pure 'arabizi' vs Arabizi+French 'mixed'.
    french_hits = [tok for tok in latin_tokens if tok in _FRENCH_MIXED_MARKERS]
    if len(french_hits) >= 2:
        return "mixed"
    if len(french_hits) >= 1 and any(k in hint for k in ("mix", "code", "hybrid", "fr")):
        return "mixed"
    return "arabizi"


def extract_json_array(raw_output: str) -> list[dict[str, Any]]:
    """Extract a JSON list of objects from raw LLM text (handles fences & chatter)."""
    text = raw_output.strip()
    if not text:
        return []

    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    candidates = [text]
    array_match = _JSON_ARRAY_RE.search(text)
    if array_match:
        candidates.append(array_match.group(0))

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
        if isinstance(parsed, dict):
            for value in parsed.values():
                if isinstance(value, list):
                    return [item for item in value if isinstance(item, dict)]
    return []


def extract_json_object(raw_output: str) -> dict[str, Any]:
    """Extract a top-level JSON object (mapping article_id -> query list) from raw LLM text."""
    text = raw_output.strip()
    if not text:
        return {}

    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    candidates = [text]
    obj_match = _JSON_OBJECT_RE.search(text)
    if obj_match:
        candidates.append(obj_match.group(0))

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return {}


def parse_query_items(
    items: list[dict[str, Any]],
    article_id: str,
    article_title: str,
    model_id: str,
    prompt_version: str,
    generated_at: str,
    seed: int,
    temperature: float | None,
    min_words: int = 3,
    max_words: int = 24,
    rejection_counts: Counter[str] | None = None,
) -> list[QueryExample]:
    """Clean, validate, deduplicate, and label a list of candidate query dicts for one article."""
    norm_title = normalize_for_dedup(article_title)
    examples: list[QueryExample] = []
    seen_norm: set[str] = set()

    for item in items:
        if not isinstance(item, dict):
            continue
        query_text = clean_whitespace(str(item.get("query", "")))
        if not query_text:
            continue

        word_count = len(query_text.split())
        if word_count < min_words or word_count > max_words:
            if rejection_counts is not None:
                rejection_counts["word_count"] += 1
            continue

        norm_q = normalize_for_dedup(query_text)
        if not norm_q or norm_q == norm_title or norm_q in seen_norm:
            if rejection_counts is not None:
                rejection_counts["duplicate_or_title"] += 1
            continue

        rejection_reason = validate_tunisian_query(query_text)
        if rejection_reason is not None:
            if rejection_counts is not None:
                rejection_counts[rejection_reason] += 1
            continue

        seen_norm.add(norm_q)
        script = infer_query_script(query_text, raw_hint=str(item.get("query_script", "")))
        if script not in VALID_QUERY_SCRIPTS:
            script = "mixed"

        metadata: dict[str, Any] = {
            "model_id": model_id,
            "prompt_version": prompt_version,
            "generated_at": generated_at,
            "seed": seed,
        }
        if temperature is not None:
            metadata["temperature"] = temperature

        examples.append(
            QueryExample(
                query_id=f"syn_{article_id}_{len(examples) + 1:02d}",
                query=query_text,
                relevant_article_ids=(article_id,),
                query_script=script,
                origin="llm_synthetic",
                writer_id="llm",
                generation_metadata=metadata,
            )
        )

    return examples


def parse_generated_queries(
    raw_output: str,
    article_id: str,
    article_title: str,
    model_id: str,
    prompt_version: str,
    generated_at: str,
    seed: int,
    temperature: float | None = None,
    min_words: int = 3,
    max_words: int = 24,
    rejection_counts: Counter[str] | None = None,
) -> list[QueryExample]:
    """Parse, validate, and label LLM-generated synthetic training queries for one article."""
    items = extract_json_array(raw_output)
    return parse_query_items(
        items=items,
        article_id=article_id,
        article_title=article_title,
        model_id=model_id,
        prompt_version=prompt_version,
        generated_at=generated_at,
        seed=seed,
        temperature=temperature,
        min_words=min_words,
        max_words=max_words,
        rejection_counts=rejection_counts,
    )


def parse_batch_generated_queries(
    raw_output: str,
    articles: list[Article],
    model_id: str,
    prompt_version: str,
    generated_at: str,
    seed: int,
    temperature: float | None = None,
    min_words: int = 3,
    max_words: int = 24,
    rejection_counts: Counter[str] | None = None,
) -> dict[str, list[QueryExample]]:
    """Parse and validate a multi-article JSON object returned by a batched LLM call."""
    parsed_obj = extract_json_object(raw_output)
    by_id: dict[str, list[QueryExample]] = {}
    for art in articles:
        raw_items = parsed_obj.get(art.article_id)
        if not isinstance(raw_items, list):
            continue
        examples = parse_query_items(
            items=[x for x in raw_items if isinstance(x, dict)],
            article_id=art.article_id,
            article_title=art.title,
            model_id=model_id,
            prompt_version=prompt_version,
            generated_at=generated_at,
            seed=seed,
            temperature=temperature,
            min_words=min_words,
            max_words=max_words,
            rejection_counts=rejection_counts,
        )
        if examples:
            by_id[art.article_id] = examples
    return by_id
