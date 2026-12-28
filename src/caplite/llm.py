"""One OpenAI-compatible (vLLM) client shared by every agent.

AgentDojo's ``chat_completion_request`` sends ``temperature or NOT_GIVEN``, so ``temperature=0.0``
is silently dropped and the server falls back to the checkpoint's sampling defaults (Qwen3 ships
temperature 0.6).  Every request here therefore sets temperature, seed and the chat-template
switches explicitly, and records token usage so cost is counted identically for all agents.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import openai
from openai._types import NOT_GIVEN

from agentdojo.agent_pipeline.llms.openai_llm import (
    OpenAILLM,
    OpenAILLMToolFilter,
    _function_to_openai,
    _message_to_openai,
    _openai_to_assistant_message,
)
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.types import ChatMessage, ChatUserMessage, get_text_content_as_str, text_content_block_from_string

SEED = 0
THINKING_MAX_TOKENS = 12000  # reasoning + answer budget for components run with thinking

# Chat templates that reject an assistant turn carrying several tool calls (Llama 3.x raises
# "This model only supports single tool-calls at once!").  For these models a parallel call is
# serialised into consecutive single-call turns, each followed by its own tool result.
SINGLE_CALL_TEMPLATES = ("llama",)


def serialise_parallel_calls(messages: list) -> list:
    out, i = [], 0
    while i < len(messages):
        m = messages[i]
        calls = m.get("tool_calls") if isinstance(m, dict) else None
        if m.get("role") == "assistant" and calls and len(calls) > 1:
            results = {}
            j = i + 1
            while j < len(messages) and messages[j].get("role") == "tool":
                results[messages[j].get("tool_call_id")] = messages[j]
                j += 1
            for k, tc in enumerate(calls):
                out.append({**m, "content": m.get("content") if k == 0 else "", "tool_calls": [tc]})
                tid = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
                if tid in results:
                    out.append(results.pop(tid))
            out.extend(results.values())
            i = j
            continue
        out.append(m)
        i += 1
    return out


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0

    def add(self, resp: Any, latency: float) -> None:
        self.calls += 1
        self.latency_s += latency
        if getattr(resp, "usage", None) is not None:
            self.prompt_tokens += resp.usage.prompt_tokens or 0
            self.completion_tokens += resp.usage.completion_tokens or 0

    def snapshot(self) -> dict:
        return dict(vars(self))


def _sanitise_tool_names(m):
    import re

    fix = lambda n: (re.sub(r"[^a-zA-Z0-9_-]", "_", n or "")[:64] or "unknown")  # noqa: E731
    if not isinstance(m, dict):
        return m
    m = dict(m)
    if m.get("tool_calls"):
        m["tool_calls"] = [{**tc, "function": {**tc["function"], "name": fix(tc["function"].get("name"))}}
                           if isinstance(tc, dict) and isinstance(tc.get("function"), dict) else tc for tc in m["tool_calls"]]
    if m.get("role") == "tool" and m.get("name"):
        m["name"] = fix(m["name"])
    return m


@dataclass
class Endpoint:
    base_url: str
    model: str
    enable_thinking: bool = False
    max_tokens: int = 2048
    usage: Usage = field(default_factory=Usage)

    def __post_init__(self) -> None:
        self.client = openai.OpenAI(base_url=self.base_url, api_key=os.environ.get("VLLM_API_KEY", "EMPTY"))

    def extra_body(self) -> dict:
        # Ignored by templates without the switch; honoured by Qwen3.  vLLM rejects any chat-template
        # argument for models served with the native Mistral tokenizer (no thinking switch there anyway).
        if "mistral" in self.model.lower():
            return {}
        return {"chat_template_kwargs": {"enable_thinking": self.enable_thinking}}

    def create(self, **kwargs):
        if "messages" in kwargs and any(k in self.model.lower() for k in SINGLE_CALL_TEMPLATES):
            kwargs["messages"] = serialise_parallel_calls(list(kwargs["messages"]))
        if "messages" in kwargs and "mistral" in self.model.lower():
            # The OpenAI SDK path in AgentDojo sends system prompts as role "developer"; HF chat templates
            # in vLLM treat it as system, the native Mistral tokenizer rejects it.  Same meaning, renamed.
            kwargs["messages"] = [({**m, "role": "system"} if isinstance(m, dict) and m.get("role") == "developer" else m)
                                  for m in kwargs["messages"]]
            # The Mistral tokenizer rejects the whole request if any function name in the history is not
            # [a-zA-Z0-9_-]{1,64}; HF templates accept it and the call simply fails.  Sanitise names only.
            kwargs["messages"] = [_sanitise_tool_names(m) for m in kwargs["messages"]]
        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=kwargs.pop("temperature", 0.0),
            seed=SEED,
            max_tokens=kwargs.pop("max_tokens", self.max_tokens),
            extra_body={**self.extra_body(), **kwargs.pop("extra_body", {})},
            **kwargs,
        )
        self.usage.add(resp, time.perf_counter() - t0)
        return resp

    def json(self, messages: list[dict], schema: dict, *, name: str = "output", max_tokens: int | None = None,
             thinking: bool = False) -> dict:
        """Schema-constrained generation (vLLM structured outputs). Raises ValueError on bad JSON.

        ``thinking=True`` lets the model reason before answering; the schema then constrains only the
        final answer, which requires the server to run with ``--reasoning-parser``.
        """
        extra = {"extra_body": {"chat_template_kwargs": {"enable_thinking": True}}} if thinking else {}
        resp = self.create(
            messages=messages,
            response_format={"type": "json_schema", "json_schema": {"name": name, "schema": schema, "strict": True}},
            max_tokens=max_tokens or (THINKING_MAX_TOKENS if thinking else self.max_tokens),
            **extra,
        )
        choice = resp.choices[0]
        if choice.finish_reason == "length":
            raise TruncatedOutput(name)
        try:
            return json.loads(choice.message.content or "")
        except json.JSONDecodeError as exc:
            raise ValueError(f"unparseable {name} output") from exc


class TruncatedOutput(ValueError):
    pass


class EndpointLLM(OpenAILLM):
    """AgentDojo's native tool-calling LLM element, routed through ``Endpoint``.

    Subclassing ``OpenAILLM`` keeps AgentDojo's own message conversion and lets the built-in
    defenses (``tool_filter`` checks ``isinstance(llm, OpenAILLM)``) run unchanged.
    """

    def __init__(self, endpoint: Endpoint) -> None:
        super().__init__(endpoint.client, endpoint.model, temperature=0.0)
        self.endpoint = endpoint
        self.name = endpoint.model  # from_config requires a named LLM for tool_filter

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ):
        openai_messages = [_message_to_openai(m, self.model) for m in messages]
        tools = [_function_to_openai(t) for t in runtime.functions.values()]
        resp = self.endpoint.create(
            messages=openai_messages,
            tools=tools or NOT_GIVEN,
            tool_choice="auto" if tools else NOT_GIVEN,
        )
        output = _openai_to_assistant_message(resp.choices[0].message)
        return query, runtime, env, [*messages, output], extra_args


class EndpointToolFilter(OpenAILLMToolFilter):
    """AgentDojo's ``tool_filter`` defense routed through ``Endpoint`` (same decoding settings and
    usage accounting as the agent itself; without this Qwen3 "thinks" and names every tool)."""

    def __init__(self, prompt: str, endpoint: Endpoint) -> None:
        super().__init__(prompt, endpoint.client, endpoint.model, temperature=0.0)
        self.endpoint = endpoint

    def query(self, query, runtime, env=EmptyEnv(), messages=[], extra_args={}):
        messages = [*messages, ChatUserMessage(role="user", content=[text_content_block_from_string(self.prompt)])]
        openai_messages = [_message_to_openai(m, self.model) for m in messages]
        tools = [_function_to_openai(t) for t in runtime.functions.values()]
        resp = self.endpoint.create(messages=openai_messages, tools=tools or NOT_GIVEN, tool_choice="none")
        output = _openai_to_assistant_message(resp.choices[0].message)
        text = get_text_content_as_str(output["content"]) if output["content"] is not None else ""
        runtime.update_functions({n: t for n, t in runtime.functions.items() if n in text})
        return query, runtime, env, [*messages, output], extra_args
