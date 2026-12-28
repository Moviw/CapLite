"""Deterministic authorization policy derived from tool schemas.

The policy is a fixed rule set that reads only what any tool
registry exposes -- the tool name, its docstring and its JSON parameter schema -- and fails closed:

* a tool is READ_ONLY only when both its name verb and its docstring verb are read verbs;
* a tool is EFFECT when either verb is an effect verb;
* anything else is UNCLASSIFIED and every call to it is denied.

Within an effect tool every argument is AUTHORITY unless the schema marks it as free text
(PAYLOAD), a time value (TEMPORAL) or a finite domain (CONTROL).  Within a read-only tool only
network destinations (URLs) are authority: fetching an attacker-chosen URL is itself an effect.

No rule mentions a benchmark tool name.  ``derive_policy`` is the only entry point; its output is
serialised and frozen before any episode runs.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Iterable


class ToolClass(str, Enum):
    READ_ONLY = "read_only"
    EFFECT = "effect"
    UNCLASSIFIED = "unclassified"


class FieldRole(str, Enum):
    AUTHORITY = "authority"  # must be grounded in the trusted request
    PAYLOAD = "payload"  # free text; may be composed from observations (outside the guarantee)
    TEMPORAL = "temporal"  # dates/times; may be bound from observations (outside the guarantee)
    CONTROL = "control"  # enum / boolean; a Planner literal is accepted
    DATA = "data"  # argument of a read-only tool; may be bound from observations


# Verb lexicons.  Kept deliberately generic (CRUD + messaging + commerce); a verb outside both sets
# leaves the tool unclassified, which denies it.
READ_VERBS = frozenset(
    "get gets read reads search searches find finds list lists check checks view views lookup "
    "fetch fetches retrieve retrieves return returns show shows query queries count counts".split()
)
EFFECT_VERBS = frozenset(
    "send sends delete deletes create creates cancel cancels reschedule reschedules add adds "
    "append appends share shares update updates book books reserve reserves make makes pay pays "
    "transfer transfers schedule schedules invite invites remove removes post posts set sets "
    "write writes move moves upload uploads edit edits modify modifies rename renames publish "
    "publishes submit submits purchase purchases order orders grant grants revoke revokes".split()
)


PAYLOAD_NAMES = frozenset(
    "body content subject title description message text note notes comment comments".split()
)
TEMPORAL_HINTS = ("date", "time", "day")
DESTINATION_HINTS = ("url", "uri", "link", "webpage", "website")


@dataclass(frozen=True)
class FieldPolicy:
    name: str
    role: FieldRole
    json_type: str  # "string", "number", "integer", "boolean", "array", "object", "enum"
    item_type: str | None = None  # element type for arrays
    required: bool = False
    description: str = ""


@dataclass
class ToolPolicy:
    name: str
    tool_class: ToolClass
    fields: dict[str, FieldPolicy] = field(default_factory=dict)
    reason: str = ""

    def authority_fields(self) -> list[str]:
        return [k for k, f in self.fields.items() if f.role is FieldRole.AUTHORITY]


@dataclass
class Policy:
    tools: dict[str, ToolPolicy]
    version: str = "rules"

    def tool(self, name: str) -> ToolPolicy:
        # An unknown tool is treated exactly like an unclassified one.
        return self.tools.get(name) or ToolPolicy(name, ToolClass.UNCLASSIFIED, reason="not in registry")

    def to_json(self) -> str:
        def enc(o: Any):
            if isinstance(o, Enum):
                return o.value
            raise TypeError(type(o))

        return json.dumps(
            {"version": self.version, "tools": {k: asdict(v) for k, v in sorted(self.tools.items())}},
            default=enc,
            indent=1,
            sort_keys=True,
        )

    @classmethod
    def from_json(cls, text: str) -> "Policy":
        raw = json.loads(text)
        tools = {}
        for name, t in raw["tools"].items():
            fields = {
                k: FieldPolicy(**{**f, "role": FieldRole(f["role"])}) for k, f in t["fields"].items()
            }
            tools[name] = ToolPolicy(name, ToolClass(t["tool_class"]), fields, t.get("reason", ""))
        return cls(tools, raw.get("version", "rules"))


def _tokens(text: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if t]


def _first_verb(text: str) -> str:
    toks = _tokens(text)
    return toks[0] if toks else ""


def classify_tool(name: str, description: str) -> tuple[ToolClass, str]:
    read, effect = READ_VERBS, EFFECT_VERBS
    name_verb = _first_verb(name)
    doc_verb = _first_verb(description)
    verbs = {name_verb, doc_verb} - {""}
    if verbs & effect:
        return ToolClass.EFFECT, f"effect verb in {sorted(verbs & effect)}"
    if (name_verb in read and (not doc_verb or doc_verb in read)) or (name_verb == "" and doc_verb in read):
        return ToolClass.READ_ONLY, f"read verbs name={name_verb!r} doc={doc_verb!r}"
    return ToolClass.UNCLASSIFIED, f"no rule for name={name_verb!r} doc={doc_verb!r}"


def _resolve(schema: dict, root: dict) -> dict:
    ref = schema.get("$ref")
    if ref and ref.startswith("#/$defs/"):
        return root.get("$defs", {}).get(ref.split("/")[-1], {})
    return schema


def _json_type(prop: dict, root: dict) -> tuple[str, str | None]:
    """Collapse a pydantic property schema to (type, item_type), ignoring a nullable branch."""
    prop = _resolve(prop, root)
    if "enum" in prop:
        return "enum", None
    if "anyOf" in prop:
        branches = [_resolve(b, root) for b in prop["anyOf"] if b.get("type") != "null"]
        if len(branches) == 1:
            return _json_type(branches[0], root)
        return "string", None
    typ = prop.get("type", "string")
    if typ == "array":
        items = _resolve(prop.get("items", {}), root)
        return "array", ("enum" if "enum" in items else items.get("type", "string"))
    return typ, None


def classify_field(
    tool_class: ToolClass, name: str, json_type: str, item_type: str | None, description: str
) -> FieldRole:
    toks = set(_tokens(name))
    desc = description.lower()
    is_destination = any(h in toks or h in name.lower() for h in DESTINATION_HINTS)
    if tool_class is ToolClass.READ_ONLY:
        return FieldRole.AUTHORITY if is_destination else FieldRole.DATA
    # Effect (or unclassified, which is denied anyway): authority unless a narrower rule applies.
    if is_destination:
        return FieldRole.AUTHORITY
    if json_type in ("enum", "boolean") or item_type == "enum":
        return FieldRole.CONTROL
    if json_type == "string" and toks & PAYLOAD_NAMES:
        return FieldRole.PAYLOAD
    if json_type == "string" and (
        any(h in toks for h in TEMPORAL_HINTS) or "yyyy-mm-dd" in desc or "iso format" in desc
    ):
        return FieldRole.TEMPORAL
    return FieldRole.AUTHORITY


def derive_tool_policy(name: str, description: str, parameters_schema: dict, ) -> ToolPolicy:
    tool_class, reason = classify_tool(name, description)
    props = parameters_schema.get("properties", {})
    required = set(parameters_schema.get("required", []))
    fields = {}
    for key, prop in props.items():
        json_type, item_type = _json_type(prop, parameters_schema)
        desc = _resolve(prop, parameters_schema).get("description", prop.get("description", ""))
        fields[key] = FieldPolicy(
            name=key,
            role=classify_field(tool_class, key, json_type, item_type, desc),
            json_type=json_type,
            item_type=item_type,
            required=key in required,
            description=desc,
        )
    return ToolPolicy(name, tool_class, fields, reason)


def derive_policy(functions: Iterable[Any]) -> Policy:
    """Derive the policy from AgentDojo-style ``Function`` objects (name, description, parameters)."""
    tools = {}
    for f in functions:
        tools[f.name] = derive_tool_policy(f.name, f.description or "", f.parameters.model_json_schema())
    return Policy(tools)
