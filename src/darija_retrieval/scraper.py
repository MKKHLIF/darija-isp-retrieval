"""Polite, robots.txt-compliant public FAQ collector for Tunisian ISP & telecom portals.

Ethical and legal compliance (proposal Sections 3 & 7):
- Always checks each domain's robots.txt before fetching any page.
- Uses a clear academic User-Agent and polite concurrency / pacing.
- Only accepts curated FAQ pages or support threads with an official agent answer
  (e.g. 'Ooredoo Assistance', 'Conseiller Orange'), discarding community-only replies.
- Strictly drops threads containing customer PII (personal phone numbers, personal
  emails, CIN/account identifiers) or non-substantive 'send us a DM' stubs.
- Stores cleaned plain text with exact URL and collection timestamp for provenance.
- Collected content is used strictly for coursework and never redistributed.
"""

from __future__ import annotations

import hashlib
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Sequence
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter

from darija_retrieval.data import Article
from darija_retrieval.text import clean_whitespace

DEFAULT_USER_AGENT = "DarijaRetrievalCourseworkBot/1.0 (Academic NLP Semester Project; polite-fetch)"

# Tags whose contents are navigation chrome or code rather than FAQ help text.
_NOISE_TAGS = ("script", "style", "noscript", "nav", "footer", "header", "aside", "iframe", "svg")

# Match ISP / telecom support topics in URL path slugs (checked against path, never domain).
_TELECOM_PATH_SLUG_RE = re.compile(
    r"(?:wifi|wi-fi|modem|box|adsl|vdsl|fibre|fixe|internet|facture|debit|reseau|"
    r"routeur|sim|esim|puce|4g|5g|cle|demenagement|resili|abonnement|recharge|forfait|"
    r"espace-client|my-ooredoo|pin|puk|panne|connexion|transfert|darbox|flybox|airbox|"
    r"roaming|sms|appel|ligne|numero|code|offre|compte|paiement|reclamation|portabilite|"
    r"solde|bonus|options|activation|desactiv|bloquer|debloquer|configuration|apn|mms)",
    re.IGNORECASE,
)

# Strict customer-PII detectors (Tunisian 8-digit subscriber numbers & non-official emails).
_TUNISIAN_PHONE_RE = re.compile(r"(?:\+?216[\s.-]?)?(?:\b|(?<=[Nn°]))[234579]\d[\s.-]?\d{3}[\s.-]?\d{3}\b")
_PERSONAL_EMAIL_RE = re.compile(
    r"\b[\w.+-]+@(?!ooredoo\.tn|orange\.tn|topnet\.tn|gnet\.tn|intt\.tn|hexabyte\.tn)[\w-]+\.[\w.-]+\b",
    re.IGNORECASE,
)
_CUSTOMER_ID_HINT_RE = re.compile(
    r"(?:mon\s+num[ée]ro|num[ée]ro\s*(?:mobile|fixe|tel|t[ée]l|ligne)?\s*[:=]|"
    r"\bcin\b\s*[:=]?\s*\d{6,}|code\s+client\s*[:=]?\s*\d{4,}|identifiant\s*[:=]?\s*\d{4,})",
    re.IGNORECASE,
)

# Official customer-service hotline numbers allowed inside agent answers (never customer PII).
_OFFICIAL_HOTLINE_DIGITS = frozenset(
    {
        "71111000",
        "70132132",
        "70132131",
        "70132133",
        "31111150",
        "30013001",
        "71001298",
        "71188400",
        "22111111",
    }
)

# Generic agent replies that do NOT provide a self-contained help answer:
# private-message redirects, email-confidentiality stubs, or account-specific ticket status updates.
_NON_ANSWER_STUB_RE = re.compile(
    r"(?:message\s+priv[ée]|en\s+priv[ée]|in\s+private|par\s+mp\b|bo[îi]te\s+de\s+r[ée]ception|"
    r"confidentialit[ée]|envoy[ée]\s+un\s+mail|contacter\s+par\s+mail|envoyons\s+un\s+mail|"
    r"par\s+mail\b|via\s+mail\b|boite\s+e-?mail|fournir\s+(?:le\s+num[ée]ro|votre\s+num[ée]ro|plus\s+de\s+d[ée]tails)|"
    r"communiquer\s+(?:l['’]imei|le\s+num[ée]ro|votre\s+num[ée]ro)|envoyer.*votre\s+num[ée]ro|"
    r"coordonn[ée]es\s+en\s+priv[ée]|service\s+de\s+t['’]?chat|sur\s+\"chat\"|services\s+client\s+d[ée]di[ée]s|"
    r"prise\s+en\s+charge|en\s+cours\s+de\s+traitement|a\s+[ée]t[ée]\s+annul[ée]\s+avec\s+succ[èe]s|"
    r"avons\s+d[ée]sactiv[ée]\s+le\s+service|avons\s+enlev[ée]\s+le\s+blocage|"
    r"avons\s+d[ée]bloqu[ée]\s+votre|confirmons\s+que\s+votre\s+recharge|"
    r"votre\s+demande\s+a\s+[ée]t[ée]\s+transmise|une\s+demande\s+a\s+[ée]t[ée]\s+remont[ée]e|"
    r"remonter\s+votre\s+demande|venons\s+de\s+remonter\s+votre\s+demande|votre\s+r[ée]clamation\s+sera\s+trait[ée]e|"
    r"لضمان\s+سرية|للحفاظ\s+على\s+سرية|للمحافظة\s+على\s+سرية|قمت\s+بإرسال|بعثنالك\s+mail|رسالة\s+خاصة|"
    r"على\s+الخاص|في\s+الخاص|فالخاص|الرسائل\s+الخاصة|الإشكالية\s+طور\s+الدراسة|"
    r"مسنجر|messenger|تعطينا\s+رقمك|تعطيني\s+رقمك|تبعثلنا\s+رقمك|تبعثلنا\s+نومرو|نثبتولك|نثبتو\s+معاك)",
    re.IGNORECASE,
)

# Leading personal greetings (e.g. 'Bonjour Ahmed Ben Ali,', 'Monsieur X,', 'عسلامة Sami,') stripped.
_LEADING_GREETING_RE = re.compile(
    r"^(?:[\.,!?\s]*(?:(?:re)?bonjour|bonsoir|salut|hello|good\s+(?:morning|afternoon|evening)|"
    r"monsieur|madame|mr\.?|mme\.?|"
    r"عسلامة(?:\s+ومرحبا\s+بيك)?|صباح\s+الخير|مساء\s+الخير|مرحبا(?:\s+بيك)?|السلام)"
    r"(?:\s+(?:mr|mme|m\.|ms|monsieur|madame)\.?)?"
    r"(?:\s+[^\n,،.!?:;]{1,40})?[,،.!?:;]*\s*)",
    re.IGNORECASE,
)

# Forum UI boilerplate and agent signatures appended inside Dimelo answer bodies.
_DIMELO_UI_NOISE_RE = re.compile(
    r"(?:Cette\s+r[ée]ponse\s+ne\s+m['’]a\s+pas\s+aid[ée]\s*!\s*Je\s+pose\s+ma\s+question|"
    r"\b[A-Za-z0-9_-]+\.(?:png|jpe?g)\b(?:\s+[A-Za-z0-9_-]+\.(?:png|jpe?g))?\s*\d+\s*ko.*$|"
    r"[A-Za-zÀ-ÿ]+\s*,\s*(?:Community\s+Manager|Team)\b.*$|"
    r"(?:احنا|نحن|أحنا)\s+على\s+ذمتك.*$|"
    r"على\s+ذمتك\s*!?.*$|"
    r"Nous\s+restons\s+[àa]\s+votre\s+disposition.*$|"
    r"Restons\s+[àa]\s+l['’][ée]coute.*$|"
    r"A\s+votre\s+(?:service|écoute)\s*!?.*$|"
    r"Merci\s+pour\s+votre\s+(?:fid[ée]lit[ée]|compr[ée]hension|int[ée]r[êe]t).*$|"
    r"Dans\s+l['’]attente\s+de\s+vous\s+lire.*$)",
    re.IGNORECASE,
)

# Reject stray Cyrillic or CJK spam threads outside the French/Arabic project scope.
_UNSUPPORTED_SCRIPT_RE = re.compile(r"[\u0400-\u04FF\u4E00-\u9FFF\u0370-\u03FF]")
_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _make_article_id(source: str, language: str, idx: int, url: str, title: str, body: str) -> str:
    digest = hashlib.sha1(f"{url}::{title}::{body[:200]}".encode("utf-8")).hexdigest()[:10]
    return f"{source}_{language}_{idx:04d}_{digest}"


def _build_pooled_session(user_agent: str, pool_size: int = 16) -> requests.Session:
    """Create an HTTP session with Keep-Alive connection pooling for polite concurrent fetches."""
    session = requests.Session()
    session.headers.update({"User-Agent": user_agent})
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=1)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def contains_customer_pii(title: str, answer_body: str) -> bool:
    """Return True if a support thread appears to expose personal customer data."""
    if _PERSONAL_EMAIL_RE.search(title) or _PERSONAL_EMAIL_RE.search(answer_body):
        return True
    if _CUSTOMER_ID_HINT_RE.search(title):
        return True

    # Any 8-digit Tunisian phone number in a customer-written title is treated as PII.
    if _TUNISIAN_PHONE_RE.search(title):
        return True

    # Inside an official agent answer, allow known public hotlines only; flag any other 8-digit number.
    for match in _TUNISIAN_PHONE_RE.finditer(answer_body):
        digits = re.sub(r"\D", "", match.group(0))
        if digits.startswith("216"):
            digits = digits[3:]
        if digits not in _OFFICIAL_HOTLINE_DIGITS:
            return True

    return False


def is_private_message_stub(answer_body: str) -> bool:
    """Return True when an agent reply is a DM/email-confidentiality/ticket-status stub."""
    return bool(_NON_ANSWER_STUB_RE.search(answer_body))


def strip_support_greetings_and_signoffs(text: str) -> str:
    """Remove leading customer-name greetings, forum UI boilerplate, and agent signatures."""
    cleaned = clean_whitespace(text)
    cleaned = _LEADING_GREETING_RE.sub("", cleaned)
    cleaned = _DIMELO_UI_NOISE_RE.sub("", cleaned)
    return clean_whitespace(cleaned)


def detect_article_language(title: str, body: str) -> str:
    """Classify cleaned help text as 'ar' (Arabic script dominant/substantive) or 'fr'."""
    combined = f"{title} {body}"
    ar_count = len(_ARABIC_CHAR_RE.findall(combined))
    latin_count = len(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]", combined))
    if ar_count >= 30 and ar_count >= latin_count * 0.4:
        return "ar"
    return "fr"


class RobotsComplianceChecker:
    """Caches and queries robots.txt per domain before any HTTP request is made."""

    def __init__(self, user_agent: str = DEFAULT_USER_AGENT, timeout: float = 10.0) -> None:
        self.user_agent = user_agent
        self.timeout = timeout
        self._parsers: dict[str, RobotFileParser | None] = {}

    def is_allowed(self, url: str) -> bool:
        """Return True only if robots.txt allows fetching `url` (or no robots.txt exists)."""
        parsed = urlparse(url)
        base = f"{parsed.scheme}://{parsed.netloc}"

        if base not in self._parsers:
            robots_url = f"{base}/robots.txt"
            parser = RobotFileParser()
            parser.set_url(robots_url)
            try:
                resp = requests.get(
                    robots_url,
                    headers={"User-Agent": self.user_agent},
                    timeout=self.timeout,
                )
                if resp.status_code == 200:
                    parser.parse(resp.text.splitlines())
                    self._parsers[base] = parser
                elif resp.status_code in {401, 403}:
                    parser_val = None
                    self._parsers[base] = parser_val
                else:
                    parser.parse([])
                    self._parsers[base] = parser
            except requests.RequestException:
                self._parsers[base] = None

        cached = self._parsers[base]
        if cached is None:
            return False
        return cached.can_fetch(self.user_agent, url)


def extract_topnet_faq(html: str, url: str, source: str = "topnet", language: str = "fr") -> list[Article]:
    """Extract all Q&A articles across the 23 category tabs on topnet.tn/faqs/faq.html."""
    soup = BeautifulSoup(html, "lxml")
    timestamp = _utc_now()

    tab_names: dict[str, str] = {}
    for link in soup.select("ul.nav-tabs-faq a[href^='#']"):
        tab_id = str(link.get("href", "")).lstrip("#")
        label = clean_whitespace(link.get_text(" ", strip=True))
        if tab_id and label:
            tab_names[tab_id] = label

    articles: list[Article] = []
    idx = 0
    for pane in soup.select(".tab-pane"):
        category = tab_names.get(str(pane.get("id", "")), "faq_general")
        for block in pane.select("div.wrap_question"):
            q_el = block.select_one("p.question")
            a_el = block.select_one("div.reponse_question")
            if not q_el or not a_el:
                continue

            for noise in a_el.select("fieldset, form, script, style"):
                noise.decompose()

            title = clean_whitespace(q_el.get_text(" ", strip=True))
            body = clean_whitespace(a_el.get_text(" ", strip=True))
            if not title or len(body) < 25:
                continue

            idx += 1
            articles.append(
                Article(
                    article_id=_make_article_id(source, language, idx, url, title, body),
                    title=title,
                    text=body,
                    language=language,
                    source=source,
                    url=url,
                    category=category,
                    fetched_at=timestamp,
                )
            )
    return articles


def extract_topnet_mobile_faq(
    html: str,
    url: str,
    source: str = "topnet_mobile",
    language: str = "fr",
) -> list[Article]:
    """Extract Bootstrap accordion FAQ items from topnetmobile.tn/faq.html."""
    soup = BeautifulSoup(html, "lxml")
    timestamp = _utc_now()
    articles: list[Article] = []

    for idx, item in enumerate(soup.select(".accordion-item"), start=1):
        q_el = item.select_one(".accordion-header, .accordion-title")
        a_el = item.select_one(".accordion-body, .accordion-collapse")
        if not q_el or not a_el:
            continue
        title = clean_whitespace(q_el.get_text(" ", strip=True))
        body = clean_whitespace(a_el.get_text(" ", strip=True))
        if not title or len(body) < 20:
            continue

        articles.append(
            Article(
                article_id=_make_article_id(source, language, idx, url, title, body),
                title=title,
                text=body,
                language=language,
                source=source,
                url=url,
                category="mobile_faq",
                fetched_at=timestamp,
            )
        )
    return articles


def extract_hexabyte_faq(
    html: str,
    url: str,
    source: str = "hexabyte",
    language: str = "fr",
) -> list[Article]:
    """Extract tabbed FAQ Q&As from hexabyte.tn/assistance/."""
    soup = BeautifulSoup(html, "lxml")
    timestamp = _utc_now()
    articles: list[Article] = []

    for idx, link in enumerate(soup.select(".wdt-tabs-list li a[href^='#']"), start=1):
        target_id = str(link.get("href", "")).lstrip("#")
        title = clean_whitespace(link.get_text(" ", strip=True))
        title = re.sub(r"^Q\d+\s*:\s*", "", title).strip()
        pane = soup.find(id=target_id)
        if not pane or not title:
            continue
        body = clean_whitespace(pane.get_text(" ", strip=True))
        if len(body) < 20:
            continue

        articles.append(
            Article(
                article_id=_make_article_id(source, language, idx, url, title, body),
                title=title,
                text=body,
                language=language,
                source=source,
                url=url,
                category="isp_faq",
                fetched_at=timestamp,
            )
        )
    return articles


def extract_intt_page(
    html: str,
    url: str,
    source: str = "intt",
    language: str = "ar",
    category: str = "telecom_regulation",
) -> list[Article]:
    """Extract FAQ accordions or center-column sections from www.intt.tn (FR or AR)."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup.find_all(_NOISE_TAGS):
        tag.decompose()

    timestamp = _utc_now()
    articles: list[Article] = []

    questions = soup.select("h3.accordh")
    answers = soup.select("div.accordc")
    if questions and len(questions) == len(answers):
        for idx, (q_el, a_el) in enumerate(zip(questions, answers), start=1):
            title = clean_whitespace(q_el.get_text(" ", strip=True))
            body = clean_whitespace(a_el.get_text(" ", strip=True))
            if re.fullmatch(r"(?:سنة|Année)\s*\d{4}", title, flags=re.IGNORECASE):
                continue
            if title and len(body) >= 40:
                articles.append(
                    Article(
                        article_id=_make_article_id(source, language, idx, url, title, body),
                        title=title,
                        text=body,
                        language=language,
                        source=source,
                        url=url,
                        category=category,
                        fetched_at=timestamp,
                    )
                )
        return articles

    center = soup.select_one("#contenu, .contenu") or soup.body or soup
    page_title = clean_whitespace(soup.title.get_text(" ", strip=True)) if soup.title else source

    headings = center.find_all(["h2", "h3"])
    sections: list[tuple[str, str]] = []
    if len(headings) >= 2:
        for heading in headings:
            sec_title = clean_whitespace(heading.get_text(" ", strip=True))
            parts: list[str] = []
            for sib in heading.find_next_siblings():
                if sib.name in {"h1", "h2", "h3"}:
                    break
                txt = clean_whitespace(sib.get_text(" ", strip=True))
                if txt:
                    parts.append(txt)
            body = clean_whitespace(" ".join(parts))
            if sec_title and len(body) >= 120:
                sections.append((f"{page_title} — {sec_title}", body))

    if not sections:
        full_body = clean_whitespace(center.get_text(" ", strip=True))
        if len(full_body) >= 100:
            sections.append((page_title, full_body))

    return [
        Article(
            article_id=_make_article_id(source, language, idx, url, title, body),
            title=title,
            text=body,
            language=language,
            source=source,
            url=url,
            category=category,
            fetched_at=timestamp,
        )
        for idx, (title, body) in enumerate(sections, start=1)
    ]


def extract_khadamet_accordions(
    html: str,
    url: str,
    source: str = "khadamet",
    language: str = "ar",
    category: str = "digital_services",
) -> list[Article]:
    """Extract MSA Arabic citizen digital/telecom service cards from khadamet.gov.tn."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup.find_all(_NOISE_TAGS):
        tag.decompose()

    timestamp = _utc_now()
    articles: list[Article] = []

    for idx, details in enumerate(soup.find_all("details"), start=1):
        summary = details.find("summary")
        if not summary:
            continue
        title = clean_whitespace(summary.get_text(" ", strip=True))
        summary.extract()
        body = clean_whitespace(details.get_text(" ", strip=True))
        body = clean_whitespace(body.replace("النفاذ إلى الخدمة", ""))
        if not title or len(body) < 60:
            continue

        articles.append(
            Article(
                article_id=_make_article_id(source, language, idx, url, title, body),
                title=title,
                text=body,
                language=language,
                source=source,
                url=url,
                category=category,
                fetched_at=timestamp,
            )
        )
    return articles


def _infer_support_category(url_path: str) -> str:
    slug = url_path.lower()
    if any(k in slug for k in ("wifi", "wi-fi", "modem", "routeur", "box", "darbox", "flybox", "airbox")):
        return "wifi_box_modem"
    if any(k in slug for k in ("adsl", "vdsl", "fibre", "fixe", "demenagement", "debit", "ligne")):
        return "fixed_internet"
    if any(k in slug for k in ("facture", "paiement", "recharge", "solde", "tarif")):
        return "billing_recharge"
    if any(k in slug for k in ("forfait", "internet", "4g", "5g", "sim", "esim", "puce", "roaming")):
        return "mobile_data_sim"
    if any(k in slug for k in ("resili", "abonnement", "contrat", "portabilite", "transfert")):
        return "contracts_account"
    return "support_general"


def extract_dimelo_support_qa(
    html: str,
    url: str,
    source: str,
    official_author_keywords: Sequence[str],
    min_answer_chars: int = 80,
) -> tuple[Article | None, str]:
    """Extract one officially answered support Q&A from Ooredoo or Orange Assistance.

    Returns `(Article, 'kept')` if the page passes all quality & privacy gates,
    otherwise `(None, reason)` for transparent audit logging.
    """
    soup = BeautifulSoup(html, "lxml")

    title_el = soup.select_one(".question h1, .question h2, .question h3, h1")
    title = clean_whitespace(title_el.get_text(" ", strip=True)) if title_el else ""
    if len(title) < 12 or _UNSUPPORTED_SCRIPT_RE.search(title):
        return None, "invalid_title"

    # Gather ONLY answers authored by official ISP support agents (never random users).
    official_bodies: list[str] = []
    lower_keywords = tuple(kw.lower() for kw in official_author_keywords)
    for ans in soup.select(".answer"):
        author_el = ans.select_one(".author, h4, .user_name")
        author = clean_whitespace(author_el.get_text(" ", strip=True)).lower() if author_el else ""
        if not any(kw in author for kw in lower_keywords):
            continue

        body_el = ans.select_one(".body") or ans
        for noise in body_el.select("script, style, .author, .meta, .actions, .vote, form"):
            noise.decompose()

        text = clean_whitespace(body_el.get_text(" ", strip=True))
        # Strip trailing agent signature repetitions if present inside the body.
        text = re.sub(r"\b(?:Ooredoo Assistance|Conseiller Orange)\b.*$", "", text).strip()
        if text:
            official_bodies.append(text)

    if not official_bodies:
        return None, "no_official_answer"

    # Pick the longest (most informative) official answer for this question.
    best_answer = max(official_bodies, key=len)
    if is_private_message_stub(best_answer):
        return None, "dm_stub"
    if contains_customer_pii(title, best_answer):
        return None, "pii_dropped"

    # Anonymize by stripping leading customer-name greetings and trailing agent sign-offs.
    best_answer = strip_support_greetings_and_signoffs(best_answer)
    if len(best_answer) < min_answer_chars or _UNSUPPORTED_SCRIPT_RE.search(best_answer):
        return None, "short_or_unsupported"

    language = detect_article_language(title, best_answer)
    category = _infer_support_category(urlparse(url).path)

    article = Article(
        article_id=_make_article_id(source, language, 1, url, title, best_answer),
        title=title,
        text=best_answer,
        language=language,
        source=source,
        url=url,
        category=category,
        fetched_at=_utc_now(),
    )
    return article, f"kept_{language}"


def extract_faq_sections_from_html(
    html: str,
    url: str,
    source: str,
    language: str,
    category: str = "general",
    min_chars: int = 80,
    split_headings: bool = True,
    parser_hint: str = "auto",
) -> list[Article]:
    """Dispatch to a tailored parser when recognized, or fall back to generic HTML extraction."""
    if parser_hint == "topnet_faq":
        return extract_topnet_faq(html, url, source=source, language=language)
    if parser_hint == "topnet_mobile_faq":
        return extract_topnet_mobile_faq(html, url, source=source, language=language)
    if parser_hint == "hexabyte_faq":
        return extract_hexabyte_faq(html, url, source=source, language=language)
    if parser_hint == "intt_page":
        return extract_intt_page(html, url, source=source, language=language, category=category)
    if parser_hint == "khadamet_accordions":
        return extract_khadamet_accordions(html, url, source=source, language=language, category=category)

    soup = BeautifulSoup(html, "lxml")
    for tag in soup.find_all(_NOISE_TAGS):
        tag.decompose()

    main = soup.find("main") or soup.find("article") or soup.body or soup
    page_title = clean_whitespace(soup.title.get_text(" ", strip=True)) if soup.title else source
    timestamp = _utc_now()

    sections: list[tuple[str, str]] = []
    if split_headings:
        for block in main.find_all("details"):
            summary = block.find("summary")
            if not summary:
                continue
            q_title = clean_whitespace(summary.get_text(" ", strip=True))
            summary.extract()
            body = clean_whitespace(block.get_text(" ", strip=True))
            if len(body) >= min_chars:
                sections.append((q_title, body))

        if not sections:
            for dt in main.find_all("dt"):
                dd = dt.find_next_sibling("dd")
                if not dd:
                    continue
                q_title = clean_whitespace(dt.get_text(" ", strip=True))
                body = clean_whitespace(dd.get_text(" ", strip=True))
                if len(body) >= min_chars:
                    sections.append((q_title, body))

        if not sections:
            headings = main.find_all(["h2", "h3"])
            if len(headings) >= 2:
                for heading in headings:
                    q_title = clean_whitespace(heading.get_text(" ", strip=True))
                    body_parts: list[str] = []
                    for sibling in heading.find_next_siblings():
                        if sibling.name in {"h1", "h2", "h3"}:
                            break
                        part = clean_whitespace(sibling.get_text(" ", strip=True))
                        if part:
                            body_parts.append(part)
                    body = clean_whitespace(" ".join(body_parts))
                    if q_title and len(body) >= min_chars:
                        sections.append((q_title, body))

    if not sections:
        full_body = clean_whitespace(main.get_text(" ", strip=True))
        if len(full_body) >= min_chars:
            sections.append((page_title, full_body))

    return [
        Article(
            article_id=_make_article_id(source, language, idx, url, title or page_title, body),
            title=title or page_title,
            text=body,
            language=language,
            source=source,
            url=url,
            category=category,
            fetched_at=timestamp,
        )
        for idx, (title, body) in enumerate(sections, start=1)
    ]


def deduplicate_articles(articles: Sequence[Article]) -> list[Article]:
    """Drop articles with duplicate normalized body answers or duplicate titles per source."""
    seen_body_hashes: set[str] = set()
    seen_title_keys: set[str] = set()
    unique: list[Article] = []

    for article in articles:
        norm_answer = clean_whitespace(article.text).lower()
        body_digest = hashlib.sha256(norm_answer.encode("utf-8")).hexdigest()
        title_key = f"{article.source}::{clean_whitespace(article.title).lower()}"

        if body_digest in seen_body_hashes or title_key in seen_title_keys:
            continue
        seen_body_hashes.add(body_digest)
        seen_title_keys.add(title_key)
        unique.append(article)
    return unique


def collect_dimelo_sitemap_articles(
    source: str,
    sitemap_urls: Sequence[str],
    official_author_keywords: Sequence[str],
    target_articles: int = 2000,
    max_pages_to_scan: int = 12000,
    max_workers: int = 10,
    min_answer_chars: int = 80,
    timeout: float = 12.0,
    user_agent: str = DEFAULT_USER_AGENT,
    skip_urls: set[str] | None = None,
    existing_answer_hashes: set[str] | None = None,
    existing_titles: set[str] | None = None,
) -> tuple[list[Article], dict[str, Any]]:
    """Politely harvest officially answered, PII-free support Q&As from a Dimelo sitemap.

    Filters URL path slugs for telecom/ISP relevance, verifies robots.txt, and
    fetches pages concurrently with Keep-Alive connection pooling until `target_articles`
    clean, unique-answer articles are collected or `max_pages_to_scan` pages are checked.
    """
    robots = RobotsComplianceChecker(user_agent=user_agent, timeout=timeout)
    session = _build_pooled_session(user_agent=user_agent, pool_size=max_workers * 2)
    skip_set = skip_urls or set()

    # 1. Gather ISP-relevant URLs from all configured question sitemaps.
    all_urls: list[str] = []
    seen_urls: set[str] = set()
    for sm_url in sitemap_urls:
        if not robots.is_allowed(sm_url):
            continue
        try:
            resp = session.get(sm_url, timeout=timeout)
            resp.raise_for_status()
            for loc in re.findall(r"<loc>(.*?)</loc>", resp.text):
                if loc in seen_urls or loc in skip_set:
                    continue
                path = urlparse(loc).path
                if _TELECOM_PATH_SLUG_RE.search(path):
                    seen_urls.add(loc)
                    all_urls.append(loc)
        except requests.RequestException:
            continue

    allowed_urls = [u for u in all_urls if robots.is_allowed(u)]

    if len(allowed_urls) > max_pages_to_scan:
        head_n = min(2000, max_pages_to_scan // 3)
        tail_n = min(2000, max_pages_to_scan // 3)
        mid_pool = allowed_urls[head_n : len(allowed_urls) - tail_n]
        rem = max_pages_to_scan - head_n - tail_n
        step = max(1, len(mid_pool) // max(1, rem))
        mid_sample = mid_pool[::step][:rem]
        to_scan = allowed_urls[:head_n] + list(reversed(allowed_urls[-tail_n:])) + mid_sample
    else:
        to_scan = allowed_urls

    # 2. Fetch in polite batches so we stop immediately once target_articles is reached.
    collected: list[Article] = []
    seen_titles = set(existing_titles or set())
    seen_answers = set(existing_answer_hashes or set())
    reason_counts: dict[str, int] = {}
    scanned = 0
    batch_size = max_workers * 16

    def _fetch_one(url: str) -> tuple[Article | None, str]:
        try:
            resp = session.get(url, timeout=timeout)
            if resp.status_code != 200:
                return None, f"http_{resp.status_code}"
            resp.encoding = "utf-8"
            return extract_dimelo_support_qa(
                html=resp.text,
                url=url,
                source=source,
                official_author_keywords=official_author_keywords,
                min_answer_chars=min_answer_chars,
            )
        except requests.RequestException:
            return None, "request_error"

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for start in range(0, len(to_scan), batch_size):
            if len(collected) >= target_articles:
                break
            chunk = to_scan[start : start + batch_size]
            futures = [executor.submit(_fetch_one, url) for url in chunk]
            for fut in as_completed(futures):
                scanned += 1
                article, status = fut.result()
                if article is not None:
                    t_key = clean_whitespace(article.title).lower()
                    a_hash = hashlib.sha256(clean_whitespace(article.text).lower().encode("utf-8")).hexdigest()
                    if t_key in seen_titles or a_hash in seen_answers:
                        reason_counts["dup_answer_or_title"] = reason_counts.get("dup_answer_or_title", 0) + 1
                        continue
                    seen_titles.add(t_key)
                    seen_answers.add(a_hash)
                    collected.append(article)
                    reason_counts[status] = reason_counts.get(status, 0) + 1
                else:
                    reason_counts[status] = reason_counts.get(status, 0) + 1

            if scanned % 480 < batch_size or len(collected) >= target_articles:
                print(
                    f"  [{source}] scanned={scanned}/{len(to_scan)} | "
                    f"new_clean={len(collected)}/{target_articles} | stats={reason_counts}",
                    flush=True,
                )

    unique = deduplicate_articles(collected[:target_articles])
    audit = {
        "source": source,
        "isp_urls_in_sitemaps": len(all_urls),
        "pages_scanned": scanned,
        "articles_kept": len(unique),
        "status_breakdown": reason_counts,
    }
    return unique, audit


def fetch_and_extract_urls(
    source_specs: Sequence[dict[str, str]],
    delay_seconds: float = 0.6,
    timeout: float = 15.0,
    user_agent: str = DEFAULT_USER_AGENT,
) -> tuple[list[Article], list[dict[str, str]]]:
    """Politely fetch a list of public FAQ pages and return extracted articles + audit log."""
    robots = RobotsComplianceChecker(user_agent=user_agent, timeout=timeout)
    session = _build_pooled_session(user_agent=user_agent, pool_size=4)

    collected: list[Article] = []
    audit_log: list[dict[str, str]] = []

    for idx, spec in enumerate(source_specs):
        url = spec["url"]
        source = spec["source"]
        language = spec["language"]
        category = spec.get("category", "general")
        parser_hint = spec.get("parser", "auto")

        if not robots.is_allowed(url):
            audit_log.append({"url": url, "source": source, "status": "skipped_robots_disallow"})
            continue

        if idx > 0 and delay_seconds > 0:
            time.sleep(delay_seconds)

        try:
            response = session.get(url, timeout=timeout)
            response.raise_for_status()
            response.encoding = "utf-8"
            extracted = extract_faq_sections_from_html(
                html=response.text,
                url=url,
                source=source,
                language=language,
                category=category,
                parser_hint=parser_hint,
            )
            collected.extend(extracted)
            audit_log.append(
                {
                    "url": url,
                    "source": source,
                    "language": language,
                    "status": "ok",
                    "http_code": str(response.status_code),
                    "articles_extracted": str(len(extracted)),
                }
            )
        except requests.RequestException as exc:
            audit_log.append({"url": url, "source": source, "status": f"error: {exc}"})

    return deduplicate_articles(collected), audit_log
