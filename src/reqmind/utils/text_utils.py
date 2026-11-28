"""Text helpers: normalisation, quote matching, ID detection, numbers, similarity."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from typing import Iterable, List, Optional, Set, Tuple

_QUOTES = str.maketrans({
    "«": '"', "»": '"', "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"',
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
    "–": "-", "—": "-", "‒": "-", "−": "-", "‐": "-", "‑": "-",
    " ": " ", " ": " ", " ": " ", " ": " ",
    "…": "...",
})
_MD_MARKUP = re.compile(r"(\*\*|__|`|~~)")


def normalize(text: str) -> str:
    """Normalisation used for quote matching: Unicode NFC, unified quotes/dashes,
    collapsed whitespace, removed soft hyphens / PDF line-break hyphenation, case-folded."""
    t = unicodedata.normalize("NFKC", text or "")
    t = t.replace("­", "")
    t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)  # hyphenated line break in PDFs
    t = t.translate(_QUOTES)
    t = _MD_MARKUP.sub("", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t.casefold()


def strip_quote_marks(quote: str) -> str:
    q = (quote or "").strip()
    q = q.strip('"«»“”„\'').strip()
    q = re.sub(r"\.{3}$|…$", "", q).strip()
    return q


def match_quote(quote: str, haystack: str) -> str:
    """Return how `quote` matches `haystack`: exact | normalized | fuzzy | none.

    * exact      — verbatim substring
    * normalized — equal after whitespace/quote/dash/case normalisation
    * fuzzy      — >= 92% similar to some window (NOT accepted as proof of existence)
    """
    q = strip_quote_marks(quote)
    if len(q) < 3:
        return "none"
    if q in haystack:
        return "exact"
    nq, nh = normalize(q), normalize(haystack)
    if nq and nq in nh:
        return "normalized"
    # Quotes stitched with "..." : every part must be present in order.
    if "..." in nq:
        parts = [p.strip() for p in nq.split("...") if p.strip()]
        pos = 0
        ok = bool(parts)
        for p in parts:
            idx = nh.find(p, pos)
            if idx < 0:
                ok = False
                break
            pos = idx + len(p)
        if ok:
            return "normalized"
    if len(nq) >= 12 and fuzzy_window_ratio(nq, nh) >= 0.92:
        return "fuzzy"
    return "none"


def fuzzy_window_ratio(needle: str, hay: str) -> float:
    if not needle or not hay:
        return 0.0
    n = len(needle)
    if n >= len(hay):
        return SequenceMatcher(None, needle, hay).ratio()
    best = 0.0
    step = max(1, n // 6)
    for start in range(0, len(hay) - n + 1, step):
        r = SequenceMatcher(None, needle, hay[start:start + n]).ratio()
        if r > best:
            best = r
            if best > 0.98:
                break
    return best


# --- Requirement IDs -----------------------------------------------------------
# Typical forms: REQ-001, FR-1, NFR-02, BR-3.1, ТР-12, REQ_005, SRS-FR-007, UC-4
_ID_CORE = r"[A-ZА-ЯЁ][A-ZА-ЯЁ0-9]{0,9}(?:[-_][A-ZА-ЯЁ]{1,10})?[-_. ]?\d{1,4}(?:\.\d{1,3}){0,3}"
LEADING_ID_RE = re.compile(
    r"^\s*(?:[-*+]\s+|\d+[.)]\s+)?(?:\|\s*)?(?:\*\*|__|\[)?\s*(?P<id>" + _ID_CORE + r")\s*(?:\*\*|__|\])?\s*(?:[:.)\]|—–-]|\s)"
)
# References: REQ-001, FR-2, НФТ-3 and single-letter forms with a hyphen (Ф-1, F-2, R-10)
REFERENCE_RE = re.compile(r"(?<![\w-])(?P<id>[A-ZА-ЯЁ]{1,10}(?:[-_][A-ZА-ЯЁ]{2,10})?[-_]\d{1,4}(?:\.\d{1,3}){0,3})(?![\w-])")

NOT_REQUIREMENT_PREFIXES = {
    "ISO", "IEC", "IEEE", "ГОСТ", "GOST", "RFC", "UTF", "SHA", "TLS", "SSL", "HTTP", "HTTPS",
    "PCI", "DSS", "AES", "RSA", "ISBN", "COVID", "MD", "API", "ГК", "СТ", "SQL", "OWASP", "WCAG",
}


def _prefix(id_: str) -> str:
    m = re.match(r"([A-ZА-ЯЁ][A-ZА-ЯЁ0-9]*(?:[-_][A-ZА-ЯЁ]+)?)", id_)
    return (m.group(1) if m else id_).upper()


def id_prefix(id_: str) -> str:
    return _prefix(id_)


def detect_leading_id(text: str) -> Optional[str]:
    """ID written at the very beginning of a segment (e.g. 'REQ-001: ...')."""
    m = LEADING_ID_RE.match(text or "")
    if not m:
        return None
    candidate = m.group("id").strip()
    if not re.search(r"[A-ZА-ЯЁ]", candidate[:1]):
        return None
    if _prefix(candidate) in NOT_REQUIREMENT_PREFIXES:
        return None
    # require at least 2 letters in the prefix, or 1 letter joined by a hyphen/underscore ('Ф-1', 'F-2');
    # this avoids false IDs such as 'A 1' or 'П 2'
    letters = len(re.sub(r"[^A-ZА-ЯЁ]", "", _prefix(candidate)))
    if letters < 2 and not re.match(r"^[A-ZА-ЯЁ][-_]\d", candidate):
        return None
    return candidate


def find_references(text: str) -> List[str]:
    out: List[str] = []
    for m in REFERENCE_RE.finditer(text or ""):
        rid = m.group("id")
        if _prefix(rid) in NOT_REQUIREMENT_PREFIXES:
            continue
        out.append(rid)
    return out


def canonical_id(id_: str) -> str:
    """REQ-001, req_1, REQ 001 -> REQ-1 (used to compare references with IDs)."""
    s = re.sub(r"[\s_.]+", "-", id_.strip().upper())
    s = re.sub(r"-+", "-", s)
    return re.sub(r"(?<=-)0+(?=\d)", "", s)


# --- Numbers & tokens ----------------------------------------------------------
_NUM_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:[   ]\d{3})+|\d+(?:[.,]\d+)?)(?![\w])")
_STOP = set(
    "и в во на по с со к ко о об от до из за для при не ни или либо а но что как это этот эта эти "
    "который которая которые должен должна должно должны может могут быть был была будет его ее её их "
    "все всех всё также так же то тот та те если когда чтобы также либо только каждый каждая каждое "
    "the a an of to in on for and or be is are must shall should will can may with by at from as".split()
)


def numbers_in(text: str) -> List[float]:
    vals: List[float] = []
    for m in _NUM_RE.finditer(text or ""):
        raw = re.sub(r"[   ]", "", m.group(1)).replace(",", ".")
        try:
            vals.append(float(raw))
        except ValueError:
            pass
    return vals


def content_tokens(text: str) -> Set[str]:
    words = re.findall(r"[a-zа-яё]{3,}", normalize(text))
    stems = set()
    for w in words:
        if w in _STOP:
            continue
        stems.add(w[:6])  # crude stemming that works acceptably for Russian
    return stems


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def text_similarity(a: str, b: str) -> float:
    na, nb = strip_id_prefix(normalize(a)), strip_id_prefix(normalize(b))
    return SequenceMatcher(None, na, nb).ratio()


def strip_id_prefix(normalized_text: str) -> str:
    return re.sub(r"^\W*[a-zа-яё][a-zа-яё0-9]{0,9}(?:[-_][a-zа-яё]{1,10})?[-_. ]?\d{1,4}(?:\.\d{1,3}){0,3}\W*", "", normalized_text)


def shorten(text: str, limit: int = 90) -> str:
    t = re.sub(r"\s+", " ", text or "").strip()
    return t if len(t) <= limit else t[: limit - 1].rstrip() + "…"


def find_span(quote: str, text: str) -> Optional[Tuple[int, int]]:
    q = strip_quote_marks(quote)
    idx = text.find(q)
    return (idx, idx + len(q)) if idx >= 0 else None
