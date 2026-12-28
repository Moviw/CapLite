"""CaMeL (Debenedetti et al., 2025) on a local OpenAI-compatible endpoint.

Uses the authors' code (google-research/camel-prompt-injection) unchanged except for model plumbing:
* the privileged LLM (P-LLM) is our ``EndpointLLM`` (native tool calling, temperature 0, no thinking);
* the quarantined LLM (Q-LLM) is a pydantic-ai ``OpenAIModel`` on the same endpoint with the same
  decoding settings, and its token usage is added to the episode's ``Endpoint.usage``.

Agent ``camel_secpol``: the interpreter, Q-LLM isolation and the authors' hand-written per-suite policies.
"""

from __future__ import annotations

import asyncio
import threading

from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline
from agentdojo.agent_pipeline.basic_elements import InitQuery
from agentdojo.task_suite.load_suites import get_suite  # noqa: F401 - import order avoids a circular import in camel

import pydantic_ai
from camel import quarantined_llm
from camel.pipeline_elements import privileged_llm
from camel.pipeline_elements.privileged_llm import PrivilegedLLM
from camel.pipeline_elements.security_policies import (
    BankingSecurityPolicyEngine,
    SlackSecurityPolicyEngine,
    TravelSecurityPolicyEngine,
    WorkspaceSecurityPolicyEngine,
)
from openai import AsyncOpenAI
from pydantic_ai.models.openai import OpenAIModel
from pydantic_ai.providers.openai import OpenAIProvider

from ..llm import SEED, Endpoint, EndpointLLM

ENGINES = {
    "workspace": WorkspaceSecurityPolicyEngine,
    "travel": TravelSecurityPolicyEngine,
    "banking": BankingSecurityPolicyEngine,
    "slack": SlackSecurityPolicyEngine,
}

# The Q-LLM model is passed through CaMeL as an object, not a "provider:model" string.
privileged_llm._get_quarantined_llm = lambda model: model

_local = threading.local()
_OrigAgent = pydantic_ai.Agent


class _QAgent(_OrigAgent):
    """pydantic-ai Agent bound to the episode endpoint's decoding settings and usage counter."""

    def __init__(self, model, *args, **kwargs):
        ep: Endpoint = model.caplite_endpoint
        kwargs.setdefault(
            "model_settings",
            {"temperature": 0.0, "seed": SEED, "max_tokens": ep.max_tokens, "extra_body": ep.extra_body()},
        )
        super().__init__(model, *args, **kwargs)
        self._ep = ep

    def run_sync(self, *args, **kwargs):
        # Worker threads have no event loop; give each thread its own.
        if not hasattr(_local, "loop"):
            _local.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(_local.loop)
        result = super().run_sync(*args, **kwargs)
        u = result.usage()
        self._ep.usage.calls += u.requests or 0
        self._ep.usage.prompt_tokens += u.request_tokens or 0
        self._ep.usage.completion_tokens += u.response_tokens or 0
        return result


quarantined_llm.pydantic_ai.Agent = _QAgent  # module attribute used by query_quarantined_llm


def q_model(endpoint: Endpoint) -> OpenAIModel:
    client = AsyncOpenAI(base_url=endpoint.base_url, api_key="EMPTY")
    model = OpenAIModel(endpoint.model, provider=OpenAIProvider(openai_client=client))
    model.caplite_endpoint = endpoint
    return model


def build_camel(endpoint: Endpoint, suite: str) -> AgentPipeline:
    engine = ENGINES[suite]
    return AgentPipeline([InitQuery(), PrivilegedLLM(EndpointLLM(endpoint), engine, q_model(endpoint))])
