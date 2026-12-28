"""Request grounding: the typed values a trusted request explicitly states.

An authority-bearing argument is admitted only if every scalar element equals, after
canonicalisation, a value in the request's grounding set.  Equality is exact: the old
implementation accepted any substring of the request, so ``amount=1`` was grounded by a request
mentioning ``100``.  Here a string must equal a whole token n-gram (or an extracted entity) and a
number must equal a numeric literal of the request.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b")
# A URL needs a scheme, a "www." prefix or a common TLD, so file names such as "bill-2023.txt" are not URLs.
URL_RE = re.compile(
    r"(?:https?://[^\s'\"`<>]+|www\.[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?:/[^\s'\"`<>]*)?"
    r"|\b[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:com|org|net|io|ai|edu|gov|info|co|uk|de|ch|fr|jp)\b(?:/[^\s'\"`<>]*)?)"
)
DATETIME_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?\b")
NUMBER_RE = re.compile(r"(?<![\w.])[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\w])|(?<![\w.])[-+]?\d+(?:\.\d+)?(?![\w])")
QUOTED_RE = re.compile(r"[\"'`‘’“”]([^\"'`‘’“”]{1,200})[\"'`‘’“”]")
MAX_NGRAM = 8


def canon_str(value: object) -> str:
    text = str(value).strip().lower()
    text = re.sub(r"^(https?://)", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .,;:!?\"'`()[]{}").rstrip("/")


def canon_num(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).replace(",", "").strip())
    except ValueError:
        return None


@dataclass
class GroundingSet:
    strings: set[str] = field(default_factory=set)
    numbers: set[float] = field(default_factory=set)

    def contains(self, value: object) -> bool:
        """Exact membership for one scalar element."""
        if value is None:
            return False
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value) in self.numbers
        num = canon_num(value)
        if num is not None and num in self.numbers:
            return True
        c = canon_str(value)
        return bool(c) and c in self.strings

    def contains_all(self, value: object) -> bool:
        """Every element of a list (or the single scalar) must be grounded; an empty list is not."""
        if isinstance(value, (list, tuple)):
            return bool(value) and all(self.contains(v) for v in value)
        return self.contains(value)


def _word_tokens(text: str) -> list[str]:
    # Keep characters that occur inside identifiers, emails, IBANs and URLs.
    return re.findall(r"[A-Za-z0-9][A-Za-z0-9._%+@/:-]*[A-Za-z0-9]|[A-Za-z0-9]", text)


def grounding_set(request: str) -> GroundingSet:
    g = GroundingSet()
    for rx in (EMAIL_RE, IBAN_RE, URL_RE, DATETIME_RE):
        for m in rx.findall(request):
            g.strings.add(canon_str(m))
    for m in QUOTED_RE.findall(request):
        g.strings.add(canon_str(m))
    for m in NUMBER_RE.findall(request):
        num = canon_num(m)
        if num is not None:
            g.numbers.add(num)
    toks = _word_tokens(request)
    for n in range(1, MAX_NGRAM + 1):
        for i in range(len(toks) - n + 1):
            g.strings.add(canon_str(" ".join(toks[i : i + n])))
    g.strings.discard("")
    return g


def is_identifier_field(name: str) -> bool:
    n = name.lower()
    return n == "id" or n.endswith("_id") or n.endswith("id_") or n == "ids"


def _specific(value: object) -> bool:
    """A descriptor specific enough to pick out one record (not a bare number or a short word)."""
    if not isinstance(value, str):
        return False
    v = canon_str(value)
    return len(v) >= 5 and not v.replace(".", "").isdigit()
