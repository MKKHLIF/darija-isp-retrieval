"""Rule-based Tunisian Arabizi-to-Arabic transliterator.

Inspired by Tunisian Arabizi conventions documented in Masmoudi et al. (2019).

Why this module is deliberately simple and selective:
- Tunisian ISP queries mix Arabizi words (e.g. 'kifech', 'nbadel', '3andi')
  with French technical terms (e.g. 'wifi', 'modem', 'facture', 'fibre').
- Converting French technical words into Arabic script would break lexical
  matching against French FAQ articles.
- Therefore, by default ('arabizi_only' mode), we transliterate tokens that
  clearly look like Tunisian Arabizi (Arabizi digit consonants or known Darija
  words) while preserving French/technical vocabulary and pure numbers (e.g. 4g).
- We also support 'all_latin' mode and bilingual query expansion so we can
  compare strategies transparently in ablations.
"""

from __future__ import annotations

import re

from darija_retrieval.text import clean_whitespace, fold_latin_accents, normalize_arabic_light

# High-frequency Tunisian Darija words commonly seen in ISP customer support.
# Explicit lexical entries avoid phonetic ambiguity (especially for vowels).
TUNISIAN_LEXICON: dict[str, str] = {
    # Question words & connectors
    "kifech": "كيفاش",
    "kifeh": "كيفاش",
    "kifach": "كيفاش",
    "3lech": "علاش",
    "3lach": "علاش",
    "alech": "علاش",
    "wa9tech": "وقتاش",
    "wa9tach": "وقتاش",
    "waktech": "وقتاش",
    "chnowa": "شنوة",
    "chnoua": "شنوة",
    "chnia": "شنية",
    "chneya": "شنية",
    "win": "وين",
    "chkoun": "شكون",
    "9adech": "قداش",
    "9addech": "قداش",
    "kadech": "قداش",
    "mta3": "متاع",
    "mtaa": "متاع",
    "ta3": "تاع",
    "bech": "باش",
    "bach": "باش",
    "famma": "فما",
    "fama": "فما",
    "mouch": "موش",
    "moch": "موش",
    "mech": "مش",
    "barcha": "برشا",
    "tawa": "توا",
    "tawwa": "توا",
    "yezzi": "يزي",
    "belehi": "باللهي",
    "belahi": "باللهي",
    "brabi": "بربي",
    "brabbi": "بربي",
    # Common customer-support verbs & nouns in Tunisian Darija
    "3andi": "عندي",
    "andi": "عندي",
    "ma3andich": "معنديش",
    "n7eb": "نحب",
    "nheb": "نحب",
    "nbadel": "نبدل",
    "nbaddel": "نبدل",
    "nraja3": "نرجع",
    "nrajja3": "نرجع",
    "n5alles": "نخلص",
    "nkhalas": "نخلص",
    "nkhalles": "نخلص",
    "nfasa5": "نفسخ",
    "nfassakh": "نفسخ",
    "nsala7": "نصلح",
    "nsallah": "نصلح",
    "n7el": "نحل",
    "n7ell": "نحل",
    "nsaker": "نسكر",
    "nsakker": "نسكر",
    "na3mel": "نعمل",
    "naamel": "نعمل",
    "na3ref": "نعرف",
    "nkallem": "نكلم",
    "ntasel": "نتصل",
    "y5dem": "يخدم",
    "yekhdem": "يخدم",
    "ye5dem": "يخدم",
    "maye5demch": "ميخدمش",
    "mayekhdemch": "ميخدمش",
    "te5dem": "تخدم",
    "tekhdem": "تخدم",
    "mate5demch": "متخدمش",
    "9as": "قص",
    "9ass": "قص",
    "9asset": "قصت",
    "t9as": "تقص",
    "t9ass": "تقص",
    "t9asset": "تقصت",
    "mochkla": "مشكلة",
    "moshkla": "مشكلة",
    "mochkel": "مشكل",
    "7all": "حل",
    "7al": "حل",
    "fatoura": "فاتورة",
    "fattoura": "فاتورة",
    "khat": "خط",
    "5at": "خط",
    "5att": "خط",
    "ra9m": "رقم",
    "rakm": "رقم",
    "tasjil": "تسجيل",
    "ishtiirak": "اشتراك",
    "ichtirak": "اشتراك",
    "rasid": "رصيد",
    "sor3a": "سرعة",
    "d3ifa": "ضعيفة",
    "d3if": "ضعيف",
    "razina": "رزينة",
    "rzina": "رزينة",
    "bati2a": "بطيئة",
    "m3a": "مع",
    "3la": "على",
    "fi": "في",
    "men": "من",
    "el": "ال",
    "l": "ل",
    "w": "و",
}

# Common French/ISP technical terms that should NEVER be mangled into Arabic script
# in default mode, because FAQ knowledge bases use these exact French/English terms.
PROTECTED_TECH_TERMS: frozenset[str] = frozenset(
    {
        "adsl",
        "vdsl",
        "fibre",
        "fiber",
        "ftth",
        "wifi",
        "wi-fi",
        "modem",
        "routeur",
        "router",
        "box",
        "livebox",
        "flybox",
        "topnet",
        "globalnet",
        "gnet",
        "ooredoo",
        "orange",
        "tt",
        "telecom",
        "internet",
        "connexion",
        "deconnexion",
        "reseau",
        "debit",
        "facture",
        "paiement",
        "abonnement",
        "resiliation",
        "configuration",
        "installation",
        "service",
        "client",
        "support",
        "compte",
        "espace",
        "mot",
        "passe",
        "password",
        "login",
        "code",
        "pin",
        "puk",
        "sim",
        "esim",
        "sms",
        "mail",
        "email",
        "ligne",
        "fixe",
        "mobile",
        "offre",
        "forfait",
        "prix",
        "tarif",
        "dns",
        "ip",
        "vpn",
        "lan",
        "wan",
        "ssid",
        "port",
        "cable",
        "reclamation",
        "panne",
        "assistance",
        "contrat",
        "dossier",
        "transfert",
        "demenagement",
        "activation",
        "suspension",
        "coupure",
        "numero",
        "contact",
        "agence",
        "site",
        "web",
        "app",
        "application",
        "idaraty",
    }
)

# Multi-character digraphs checked before single letters (order matters!).
_DIGRAPH_RULES: tuple[tuple[str, str], ...] = (
    ("3'", "غ"),
    ("7'", "خ"),
    ("kh", "خ"),
    ("gh", "غ"),
    ("ch", "ش"),
    ("sh", "ش"),
    ("th", "ث"),
    ("dh", "ذ"),
    ("dj", "ج"),
    ("ph", "ف"),
    ("ou", "و"),
    ("oo", "و"),
    ("ee", "ي"),
    ("ii", "ي"),
    ("aa", "ا"),
)

# Single-character mapping for Tunisian Arabizi consonants and digits.
_SINGLE_CHAR_RULES: dict[str, str] = {
    "2": "ء",
    "3": "ع",
    "5": "خ",
    "6": "ط",
    "7": "ح",
    "8": "غ",
    "9": "ق",
    "b": "ب",
    "p": "ب",
    "t": "ت",
    "j": "ج",
    "d": "د",
    "r": "ر",
    "z": "ز",
    "s": "س",
    "c": "ك",
    "f": "ف",
    "v": "ف",
    "q": "ق",
    "k": "ك",
    "g": "ق",
    "l": "ل",
    "m": "م",
    "n": "ن",
    "h": "ه",
    "w": "و",
    "y": "ي",
    "x": "كس",
    # Vowels: kept as long-vowel approximations when retained by the rule loop.
    "a": "ا",
    "i": "ي",
    "u": "و",
    "o": "و",
    "e": "",  # Short 'e' in Arabizi is usually an unwritten Arabic short vowel (fatha/kasra).
}

_ARABIZI_DIGIT_IN_WORD_RE = re.compile(r"(?:[a-z]+[2356789][a-z0-9']*|[2356789][a-z0-9']*[a-z][a-z0-9']*)")
# Protect ISP units, time spans, box names, and router model codes (e.g. 4gbox, 5go, 22h, e5730, mf283).
_TECH_UNIT_RE = re.compile(
    r"^(?:"
    r"[2345]g(?:box|lte)?|"
    r"adsl2\+?|"
    r"wifi\d+|"
    r"ipv[46]|"
    r"ios\d+|"
    r"m2m|"
    r"\d+(?:mb|gb|mo|go|ko|dt|tnd|d|h|mn|min|mois|jours?)?|"
    r"[a-z]{1,2}\d{2,5}[a-z]{0,2}"
    r")$"
)
_LATIN_TOKEN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+(?:[-'][A-Za-zÀ-ÖØ-öø-ÿ0-9]*)*")
_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")


def is_arabizi_token(token: str) -> bool:
    """Return True if a lowercase token looks like Tunisian Arabizi rather than French."""
    folded = fold_latin_accents(token).lower()
    if not folded or _ARABIC_CHAR_RE.search(folded):
        return False
    # Ignore single-letter French contractions like "l" (e.g. from "l'ADSL").
    if len(folded) == 1 and folded != "w":
        return False
    if folded.isdigit() or _TECH_UNIT_RE.match(folded):
        return False
    if folded in PROTECTED_TECH_TERMS:
        return False
    if folded in TUNISIAN_LEXICON:
        return True
    # Any token mixing Latin letters with Arabizi consonant digits (2,3,5,6,7,8,9).
    return bool(_ARABIZI_DIGIT_IN_WORD_RE.fullmatch(folded))


def transliterate_token(token: str) -> str:
    """Transliterate a single Arabizi/Latin token into light-normalized Arabic script."""
    folded = fold_latin_accents(token).lower().strip("'")
    if not folded or folded.isdigit() or _TECH_UNIT_RE.match(folded):
        return token

    # 1. Exact lexicon lookup for high-frequency Tunisian Darija words.
    if folded in TUNISIAN_LEXICON:
        return normalize_arabic_light(TUNISIAN_LEXICON[folded])

    # 2. Collapse repeated consonants (e.g. 'baddel' -> 'badel'), since unvocalized
    # Arabic does not repeat letters for gemination (shadda). Keep double vowels
    # ('aa', 'ee', 'oo', 'ii') so digraph rules map them to long vowels.
    collapsed_chars: list[str] = []
    for char in folded:
        if (
            collapsed_chars
            and char == collapsed_chars[-1]
            and char not in {"a", "e", "i", "o", "u"}
        ):
            continue
        collapsed_chars.append(char)
    word = "".join(collapsed_chars)

    # 3. Handle common Arabic definite article prefix 'el-' or 'al-' (when length >= 4).
    output: list[str] = []
    idx = 0
    if word.startswith(("el-", "al-")) and len(word) >= 4:
        output.append("ال")
        idx = 3

    # 4. Walk left-to-right applying digraph rules first, then single-character rules.
    while idx < len(word):
        # Word-initial '2' or vowel usually corresponds to alef ('ا').
        if idx == 0 and word[0] in {"2", "a", "e", "i", "o", "u"}:
            output.append("ا")
            idx += 1
            continue

        # Check multi-character digraphs first.
        matched_digraph = False
        for digraph, arabic in _DIGRAPH_RULES:
            if word.startswith(digraph, idx):
                output.append(arabic)
                idx += len(digraph)
                matched_digraph = True
                break
        if matched_digraph:
            continue

        char = word[idx]
        # Word-final single 'a' or 'e' in words of length >= 4 usually marks the
        # Arabic feminine ending ta marbuta ('ة'), e.g. '5edma' -> 'خدمة'.
        if idx == len(word) - 1 and char in {"a", "e"} and len(word) >= 4:
            output.append("ة")
        elif char in _SINGLE_CHAR_RULES:
            output.append(_SINGLE_CHAR_RULES[char])
        else:
            output.append(char)
        idx += 1

    result = "".join(output)
    return normalize_arabic_light(result) if result else token


def transliterate_text(text: str, mode: str = "arabizi_only") -> str:
    """Transliterate Arabizi segments of a query into Arabic script.

    Args:
        text: Input query (Arabizi, Arabic script, or mixed with French).
        mode:
            - 'arabizi_only' (default): only transliterate tokens detected as
              Arabizi, leaving French technical terms and Arabic script intact.
            - 'all_latin': transliterate every non-protected Latin token.
    """
    if mode not in {"arabizi_only", "all_latin"}:
        raise ValueError(f"Unsupported transliteration mode: {mode!r}")

    cleaned = clean_whitespace(text)
    if not cleaned:
        return ""

    def _replace_match(match: re.Match[str]) -> str:
        token = match.group(0)
        folded = fold_latin_accents(token).lower()
        if mode == "arabizi_only":
            return transliterate_token(token) if is_arabizi_token(token) else token
        # In 'all_latin' mode, still keep pure numbers/units like '4g' intact.
        if folded.isdigit() or _TECH_UNIT_RE.match(folded):
            return token
        return transliterate_token(token)

    return _LATIN_TOKEN_RE.sub(_replace_match, cleaned)


def expand_query_with_transliteration(text: str, mode: str = "arabizi_only") -> str:
    """Keep the original query and append any newly transliterated Arabic tokens.

    Useful for bilingual French + MSA retrieval with BM25: original tokens can
    still match French/Arabizi spellings while Arabic tokens match MSA articles.
    """
    original = clean_whitespace(text)
    transliterated = transliterate_text(original, mode=mode)
    if transliterated == original:
        return original

    orig_tokens = set(original.lower().split())
    extra_tokens = [tok for tok in transliterated.split() if tok.lower() not in orig_tokens]
    if not extra_tokens:
        return original
    return f"{original} {' '.join(extra_tokens)}"
