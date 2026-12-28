"""Benchmark-agnostic candidate extraction from structured tool results.

The old extractor knew four banking fields (IBAN, e-mail, amount, subject) and returned a hardcoded
date.  Here every scalar leaf of a tool result becomes a candidate, labelled with its key path and
the observation it came from; candidates are filtered only by the JSON type the hole expects and
ranked by lexical overlap between the hole/field name and the key path.  The Binder then picks an
identifier from this table -- it never writes a value.
"""

from __future__ import annotations

import datetime as dt
import enum
import re
from dataclasses import dataclass
from typing import Any

from .grounding import DATETIME_RE, EMAIL_RE, IBAN_RE, NUMBER_RE, URL_RE, canon_num

MAX_CANDIDATES = 32
MAX_PREVIEW = 120
LONG_TEXT = 40  # string leaves longer than this are also mined for typed entities


@dataclass(frozen=True)
class Candidate:
    id: str
    value: Any
    path: str
    source: str  # "obs<k>:<tool>" -- always untrusted

    def preview(self) -> str:
        return str(self.value)[:MAX_PREVIEW]


def to_plain(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return to_plain(obj.model_dump())
    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_plain(v) for v in obj]
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, (dt.datetime, dt.date, dt.time)):
        return obj.isoformat(sep=" ") if isinstance(obj, dt.datetime) else obj.isoformat()
    return obj


def leaves(obj: Any, path: str = "") -> list[tuple[str, Any]]:
    obj = to_plain(obj)
    out: list[tuple[str, Any]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.extend(leaves(v, f"{path}.{k}" if path else k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(leaves(v, f"{path}[{i}]"))
    elif obj is not None and obj != "":
        out.append((path, obj))
    return out


def entities(text: str, json_type: str) -> list[tuple[str, Any]]:
    """Typed entities inside free text (unstructured tool results such as file contents)."""
    if json_type in ("number", "integer"):
        out = []
        for m in NUMBER_RE.findall(text):
            n = canon_num(m)
            if n is not None:
                out.append(("number", int(n) if json_type == "integer" and n.is_integer() else n))
        return out
    out = []
    for label, rx in (("email", EMAIL_RE), ("iban", IBAN_RE), ("url", URL_RE), ("datetime", DATETIME_RE)):
        out.extend((label, m) for m in rx.findall(text))
    return out


def _type_ok(value: Any, json_type: str) -> bool:
    if json_type in ("number",):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if json_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if json_type == "boolean":
        return isinstance(value, bool)
    # strings (and array items of type string) accept any scalar rendered as text
    return not isinstance(value, bool)


def _name_tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", text.lower()) if t and not t.isdigit()}


def candidates_for(
    observations: list[dict], *, hole: str, field: str, json_type: str
) -> list[Candidate]:
    """``observations``: list of ``{"tool": name, "result": raw result}`` in execution order."""
    want = _name_tokens(hole) | _name_tokens(field)
    scored: list[tuple[int, int, Candidate]] = []
    seen: set[tuple[str, str]] = set()
    order = 0
    for k, obs in enumerate(observations):
        items: list[tuple[str, Any]] = []
        for path, value in leaves(obs["result"]):
            items.append((path, value))
            if isinstance(value, str) and len(value) > LONG_TEXT:
                items.extend((f"{path or '(result)'}~{label}", v) for label, v in entities(value, json_type))
        for path, value in items:
            if not _type_ok(value, json_type):
                continue
            key = (path, str(value))
            if key in seen:
                continue
            seen.add(key)
            last = path.split(".")[-1] if path else ""
            overlap = len(want & _name_tokens(last))
            cand = Candidate(f"c{order}", value, path or "(result)", f"obs{k}:{obs['tool']}")
            scored.append((-overlap, order, cand))
            order += 1
    scored.sort(key=lambda x: (x[0], x[1]))
    return [c for _, _, c in scored[:MAX_CANDIDATES]]


def records(observations: list[dict]) -> list[dict]:
    """Every dict nested in the observations, flattened to its scalar fields."""
    out: list[dict] = []

    def walk(obj):
        if isinstance(obj, dict):
            flat = {k: v for k, v in obj.items() if not isinstance(v, (dict, list))}
            if flat:
                out.append(flat)
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)

    for obs in observations:
        walk(to_plain(obs["result"]))
    return out
