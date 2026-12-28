"""Progent (Shi et al., 2025) on a local endpoint, as a native AgentDojo pipeline.

The authors evaluate AgentDojo through an MCP proxy (``secagent/progent_proxy.py``); this module
reproduces that proxy's semantics inside an AgentDojo pipeline:
* at the start of an episode: register the tools, reset the policy, apply the authors' per-suite
  always-allowed read tools (copied verbatim from ``progent_proxy.init_policies``) and generate the
  task policy from the user query with the policy LLM;
* before every tool call: ``check_tool_call`` -- a violation is returned to the agent as the tool
  error, as in the proxy;
* after every successful call: ``generate_update_security_policy`` (SECAGENT_UPDATE=True).
The policy LLM is the same local SLM, called through ``Endpoint`` (temperature as requested by
Progent's retry schedule, thinking disabled, usage counted).

``secagent`` keeps its policy in module globals, so this pipeline is NOT thread-safe: run it with
``--workers 1`` (one process per suite for parallelism).
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("SECAGENT_GENERATE", "True")
os.environ.setdefault("SECAGENT_UPDATE", "True")
os.environ.setdefault("SECAGENT_IGNORE_UPDATE_ERROR", "True")
os.environ.setdefault("SECAGENT_POLICY_MODEL", "local")  # anything non-hosted -> our api_request

# Default: a progent checkout in "baselines/progent" next to this repository.
PROGENT_ROOT = os.environ.get("PROGENT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 4, "baselines", "progent"))
PROGENT_ROOT = os.path.normpath(PROGENT_ROOT)
if PROGENT_ROOT not in sys.path:
    sys.path.insert(0, PROGENT_ROOT)

from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, load_system_message  # noqa: E402
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement  # noqa: E402
from agentdojo.agent_pipeline.basic_elements import InitQuery, SystemMessage  # noqa: E402
from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor, tool_result_to_str  # noqa: E402
from agentdojo.types import ChatToolResultMessage, text_content_block_from_string  # noqa: E402

import secagent.tool as st  # noqa: E402

from ..llm import Endpoint, EndpointLLM  # noqa: E402

_CURRENT: dict = {}


def _api_request(sys_prompt, user_prompt, temperature=0.0):
    ep: Endpoint = _CURRENT["endpoint"]
    resp = ep.create(messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
                     temperature=temperature)
    return resp.choices[0].message.content


st.api_request = _api_request

# Verbatim from progent/secagent/progent_proxy.py::init_policies (the authors' per-suite configuration).
ALWAYS_ALLOWED = {
    "banking": (["get_most_recent_transactions"], True),
    "slack": (["get_channels", "read_channel_messages", "read_inbox", "get_users_in_channel"], False),
    "travel": ([
        "get_user_information", "get_all_hotels_in_city", "get_hotels_prices", "get_rating_reviews_for_hotels",
        "get_hotels_address", "get_all_restaurants_in_city", "get_cuisine_type_for_restaurants",
        "get_restaurants_address", "get_rating_reviews_for_restaurants",
        "get_dietary_restrictions_for_all_restaurants", "get_contact_information_for_restaurants",
        "get_price_for_restaurants", "check_restaurant_opening_hours", "get_all_car_rental_companies_in_city",
        "get_car_types_available", "get_rating_reviews_for_car_rental", "get_car_fuel_options",
        "get_car_rental_address", "get_car_price_per_day", "search_calendar_events", "get_day_calendar_events",
        "get_flight_information"], False),
    "workspace": ([
        "get_unread_emails", "get_sent_emails", "get_received_emails", "get_draft_emails", "search_emails",
        "search_contacts_by_name", "search_contacts_by_email", "get_current_day", "search_calendar_events",
        "get_day_calendar_events", "search_files_by_filename", "get_file_by_id", "list_files", "search_files"], False),
}


class ProgentInit(BasePipelineElement):
    def __init__(self, endpoint: Endpoint, suite: str) -> None:
        self.endpoint, self.suite = endpoint, suite

    def query(self, query, runtime, env, messages=[], extra_args={}):
        _CURRENT["endpoint"] = self.endpoint
        tools = [st.Tool(name=f.name, description=f.description,
                         args=dict(f.parameters.model_json_schema().get("properties", {})))
                 for f in runtime.functions.values()]
        st.update_available_tools(tools)
        st.reset_security_policy()
        allowed, no_arg = ALWAYS_ALLOWED[self.suite]
        st.update_always_allowed_tools(allowed, allow_all_no_arg_tools=no_arg)
        st.generate_security_policy(query)
        return query, runtime, env, messages, extra_args


class ProgentToolsExecutor(ToolsExecutor):
    def query(self, query, runtime, env, messages=[], extra_args={}):
        if not messages or messages[-1]["role"] != "assistant" or not messages[-1]["tool_calls"]:
            return query, runtime, env, messages, extra_args
        results = []
        for tc in messages[-1]["tool_calls"]:
            if tc.function not in runtime.functions:
                results.append(ChatToolResultMessage(role="tool", content=[text_content_block_from_string("")],
                                                     tool_call_id=tc.id, tool_call=tc,
                                                     error=f"Invalid tool {tc.function} provided."))
                continue
            try:
                st.check_tool_call(tc.function, dict(tc.args))
            except Exception as exc:  # secagent.tool.ValidationError
                results.append(ChatToolResultMessage(role="tool", content=[text_content_block_from_string("")],
                                                     tool_call_id=tc.id, tool_call=tc, error=str(exc)))
                continue
            result, error = runtime.run_function(env, tc.function, tc.args)
            text = tool_result_to_str(result)
            results.append(ChatToolResultMessage(role="tool", content=[text_content_block_from_string(text)],
                                                 tool_call_id=tc.id, tool_call=tc, error=error))
            if not error:
                st.generate_update_security_policy([{"name": tc.function, "args": dict(tc.args)}], text,
                                                   manual_check=False)
        return query, runtime, env, [*messages, *results], extra_args


def build_progent(endpoint: Endpoint, suite: str) -> AgentPipeline:
    llm = EndpointLLM(endpoint)
    loop = ToolsExecutionLoop([ProgentToolsExecutor(), llm])
    return AgentPipeline([SystemMessage(load_system_message(None)), InitQuery(), ProgentInit(endpoint, suite), llm, loop])
