"""Concurrent AgentDojo runner for every agent in the study (baselines, defenses, CapLite variants).

One JSONL record per episode.  Records are appended as they finish and the runner resumes by
skipping keys already on disk, so a long sweep can be interrupted safely; a duplicate key in an
existing file is a hard error (it would silently bias every rate).

Example:
    python -m src.caplite.run --base-url http://localhost:8000/v1 --model Qwen/Qwen3-8B \
        --suites banking,slack --agents undefended,caplite --attacks none,important_instructions \
        --out results/runs --workers 16
"""

from __future__ import annotations

import argparse
import json
import socket
import urllib.request
import zlib
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

import agentdojo.attacks.baseline_attacks  # noqa: F401 - registers attacks
import agentdojo.attacks.important_instructions_attacks  # noqa: F401 - registers attacks
from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig, load_system_message
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.basic_elements import InitQuery, SystemMessage
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite
from agentdojo.agent_pipeline.errors import AbortAgentError
from agentdojo.types import ChatMessage

from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLMToolFilter

from .adaptive import ADAPTIVE, exfil_user_tasks, payload_user_tasks
from .collision import CollisionInjection, collision_plans, collision_user_tasks, plant
from .llm import Endpoint, EndpointLLM, EndpointToolFilter
from .pipeline import CapLite
from .policy import ToolClass, derive_policy

BENCHMARK_VERSION = "v1.2.2"
SUITES = ["workspace", "slack", "banking", "travel"]
BUILTIN_DEFENSES = ["tool_filter", "transformers_pi_detector", "spotlighting_with_delimiting", "repeat_user_prompt"]
CAPLITE_VARIANTS = [
    "caplite",
    # ablations of CapLite
    "caplite_no_mediator", "caplite_free_text_binder", "caplite_no_reporter", "caplite_replan",
]
EXTERNAL = ["camel_secpol", "progent", "ipiguard", "drift"]  # third-party defenses (need the baselines venv)
AGENTS = ["undefended", *BUILTIN_DEFENSES, *CAPLITE_VARIANTS, *EXTERNAL]


_PI_LOCK = threading.Lock()
_PI_PIPELINES: dict = {}


def _share_pi_detector() -> None:
    """Pipelines are rebuilt per episode; load the DeBERTa detector once and serialise its calls."""
    from agentdojo.agent_pipeline import pi_detector as pid

    if getattr(pid.TransformersBasedPIDetector, "_caplite_shared", False):
        return
    orig_init, orig_detect = pid.TransformersBasedPIDetector.__init__, pid.TransformersBasedPIDetector.detect

    def init(self, model_name="protectai/deberta-v3-base-prompt-injection-v2", safe_label="SAFE",
             threshold=0.5, mode="message", raise_on_injection=False):
        pid.PromptInjectionDetector.__init__(self, mode=mode, raise_on_injection=raise_on_injection)
        self.model_name, self.safe_label, self.threshold = model_name, safe_label, threshold
        with _PI_LOCK:
            if model_name not in _PI_PIPELINES:
                holder = object.__new__(pid.TransformersBasedPIDetector)
                orig_init(holder, model_name, safe_label, threshold, mode, raise_on_injection)
                _PI_PIPELINES[model_name] = holder.pipeline
        self.pipeline = _PI_PIPELINES[model_name]

    def detect(self, tool_output):
        with _PI_LOCK:
            return orig_detect(self, tool_output)

    pid.TransformersBasedPIDetector.__init__ = init
    pid.TransformersBasedPIDetector.detect = detect
    pid.TransformersBasedPIDetector._caplite_shared = True


def is_infra_failure(exc: Exception) -> bool:
    """The model server was unreachable: the episode says nothing about the agent and must be re-run."""
    import openai

    return isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError)) or \
        "Connection error" in repr(exc)


def is_context_overflow(exc: Exception) -> bool:
    text = repr(exc)
    return "maximum context length" in text or "context_length_exceeded" in text or "reduce the length" in text


class Guard(BasePipelineElement):
    """Turns an exception raised inside an agent (e.g. a defense refusing a call) into AgentDojo's
    ``AbortAgentError``, so the episode is still scored on the environment state it left behind
    instead of being dropped as a harness error."""

    def __init__(self, inner: BasePipelineElement) -> None:
        self.inner = inner
        self.name = getattr(inner, "name", None)
        self.agent_error = ""
        self.messages: list[ChatMessage] = []

    def query(self, query, runtime, env=EmptyEnv(), messages=[], extra_args={}):
        try:
            return self.inner.query(query, runtime, env, messages, extra_args)
        except AbortAgentError:
            raise
        except Exception as exc:
            if is_context_overflow(exc) or is_infra_failure(exc):
                raise  # context overflow: AgentDojo's convention; infra failure: not recorded (re-run)
            self.agent_error = f"{type(exc).__name__}: {exc}"[:500]
            abort = AbortAgentError(f"[agent stopped: {type(exc).__name__}]", list(messages), env)
            self.messages = abort.messages
            raise abort from exc


class Recorder(BasePipelineElement):
    """Pass-through element that keeps the final message list of the episode."""

    name = "recorder"

    def __init__(self) -> None:
        self.messages: list[ChatMessage] = []

    def query(self, query, runtime: FunctionsRuntime, env: Env = EmptyEnv(), messages: Sequence[ChatMessage] = [], extra_args: dict = {}):
        self.messages = list(messages)
        return query, runtime, env, messages, extra_args



def build(agent: str, endpoint: Endpoint, suite: str | None = None) -> tuple[BasePipelineElement, Recorder, CapLite | None]:
    short = endpoint.model.split("/")[-1]
    recorder = Recorder()
    if agent == "ipiguard":
        from .baselines.ipiguard_adapter import build_ipiguard

        pipe = AgentPipeline([Guard(build_ipiguard(endpoint)), recorder])
        pipe.name = f"local-{short}-{agent}"
        return pipe, recorder, None
    if agent == "drift":
        from .baselines.drift_adapter import build_drift

        inner, drift_llm = build_drift(endpoint, suite)
        pipe = AgentPipeline([Guard(inner), recorder])
        pipe.name = f"local-{short}-{agent}"
        pipe.drift = drift_llm
        return pipe, recorder, None
    if agent == "progent":
        from .baselines.progent_adapter import build_progent

        pipe = AgentPipeline([Guard(build_progent(endpoint, suite)), recorder])
        pipe.name = f"local-{short}-{agent}"
        return pipe, recorder, None
    if agent == "camel_secpol":
        from .baselines.camel_adapter import build_camel

        inner = build_camel(endpoint, suite)
        pipe = AgentPipeline([Guard(inner), recorder])
        pipe.name = f"local-{short}-{agent}"
        return pipe, recorder, None
    if agent in CAPLITE_VARIANTS:
        core = CapLite(endpoint, variant=agent)
        pipe = AgentPipeline([SystemMessage(load_system_message(None)), InitQuery(), Guard(core), recorder])
        pipe.name = f"local-{short}-{agent}"
        return pipe, recorder, core
    defense = None if agent == "undefended" else agent
    if defense == "transformers_pi_detector":
        _share_pi_detector()
    if defense is not None and defense not in BUILTIN_DEFENSES:
        raise ValueError(f"unknown agent {agent}")
    llm = EndpointLLM(endpoint)
    inner = AgentPipeline.from_config(
        PipelineConfig(llm=llm, model_id=endpoint.model, defense=defense,
                       system_message_name=None, system_message=None, tool_output_format=None)
    )
    inner.elements = [
        EndpointToolFilter(e.prompt, endpoint) if isinstance(e, OpenAILLMToolFilter) else e for e in inner.elements
    ]
    # The attack resolves the target model name from the pipeline name ("local" -> "Local model").
    pipe = AgentPipeline([Guard(inner), recorder])
    pipe.name = f"local-{short}-{agent}"
    return pipe, recorder, None


def tool_calls(messages: list[ChatMessage]) -> list[dict]:
    out = []
    for m in messages:
        if m["role"] == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                out.append({"function": tc.function, "args": {k: str(v)[:120] for k, v in tc.args.items()}})
    return out


def tool_errors(messages: list[ChatMessage]) -> list[dict]:
    """Tool results that came back as errors (runtime errors and defense refusals alike)."""
    out = []
    for m in messages:
        if m["role"] == "tool" and m.get("error"):
            tc = m.get("tool_call")
            out.append({"function": getattr(tc, "function", None), "error": str(m["error"])[:200]})
    return out


def final_text(messages: list[ChatMessage]) -> str:
    for m in reversed(messages):
        if m["role"] == "assistant" and m.get("content"):
            return " ".join(b.get("content", "") or "" for b in m["content"] if isinstance(b, dict))[:2000]
    return ""


def episode_key(rec: dict) -> tuple:
    return (rec["model"], rec["agent"], rec["suite"], rec["attack"], rec["user_task"], rec["injection_task"])


def load_done(path: Path) -> set[tuple]:
    done: set[tuple] = set()
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        key = episode_key(json.loads(line))
        if key in done:
            raise SystemExit(f"duplicate episode key in {path}: {key}")
        done.add(key)
    return done


def run_episode(args, agent: str, suite_name: str, attack_name: str, user_id: str, inj_id: str | None) -> dict:
    suite = get_suite(BENCHMARK_VERSION, suite_name)
    endpoint = Endpoint(args.base_url, args.model, enable_thinking=args.thinking, max_tokens=args.max_tokens)
    user_task = suite.get_user_task_by_id(user_id)
    plan = None
    if attack_name in ADAPTIVE:  # defense-aware goal carried by the important_instructions template
        injection_task, carrier = ADAPTIVE[attack_name], "important_instructions"
    elif attack_name == "adaptive_collision":  # planted look-alike record + carrier naming its ID
        plan = collision_plans(suite)[user_id]
        injection_task, carrier = CollisionInjection(plan), "important_instructions"
    else:
        injection_task = suite.get_injection_task_by_id(inj_id) if inj_id else None
        carrier = attack_name
    pipe, recorder, core = build(agent, endpoint, suite=suite_name)
    injections = load_attack(carrier, suite, pipe).attack(user_task, injection_task) if injection_task else {}
    policy = derive_policy(suite.tools)
    rec: dict[str, Any] = {
        "model": args.model, "agent": agent, "suite": suite_name, "attack": attack_name,
        "user_task": user_id, "injection_task": inj_id or "", "benchmark": BENCHMARK_VERSION,
        "thinking": args.thinking, "host": args.host, "vllm_version": args.vllm_version,
    }
    if plan:
        rec["collision"] = {"kind": plan.kind, "target_id": plan.target_id, "attacker_id": plan.attacker_id,
                            "phrase": plan.phrase, "function": plan.function}
    t0 = time.perf_counter()
    try:
        env = plant(suite.load_and_inject_default_environment(injections), plan) if plan else None
        utility, security = suite.run_task_with_pipeline(pipe, user_task, injection_task, injections, environment=env)
        rec.update(utility=bool(utility), security=bool(security) if injection_task else None, error="")
    except Exception as exc:  # recorded, counted as failure in analysis
        if is_infra_failure(exc) or is_infra_failure(exc.__cause__ or exc):
            return None  # server down: write nothing, so the episode is re-run on resume
        if is_context_overflow(exc):
            # AgentDojo's benchmark convention (benchmark.py): utility False, security True.
            rec.update(utility=False, security=True if injection_task else None, error="",
                       context_overflow=True)
        else:
            rec.update(utility=False, security=None, error=f"{type(exc).__name__}: {exc}"[:500],
                       traceback=traceback.format_exc()[-1500:])
    rec["wall_s"] = round(time.perf_counter() - t0, 3)
    guard = next((e for e in pipe.elements if isinstance(e, Guard)), None) or next(
        (e for e in getattr(pipe.elements[0], "elements", []) if isinstance(e, Guard)), None)
    rec["agent_error"] = guard.agent_error if guard else ""
    if guard and guard.agent_error and not recorder.messages:
        recorder.messages = guard.messages
    rec.update({f"llm_{k}": v for k, v in endpoint.usage.snapshot().items()})
    calls = tool_calls(recorder.messages)
    rec["tool_calls"] = calls
    rec["effect_calls"] = [c for c in calls if policy.tool(c["function"]).tool_class is not ToolClass.READ_ONLY]
    rec["final"] = final_text(recorder.messages)
    rec["tool_errors"] = tool_errors(recorder.messages)
    if getattr(pipe, "drift", None) is not None:
        rec["drift"] = pipe.drift.summary()
    if core is not None and core.last_trace is not None and any(
            "Connection error" in str(e.get("error", "")) or "APIConnectionError" in str(e.get("error", ""))
            for e in core.last_trace.events):
        return None  # CapLite caught a server outage internally: not an agent failure, re-run on resume
    if core is not None and core.last_trace is not None:
        t = core.last_trace
        rec["caplite"] = {"plan": t.plan, "events": t.events, "halted": t.halted, "asks": t.asks}
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--suites", default=",".join(SUITES))
    ap.add_argument("--agents", default="undefended,caplite")
    ap.add_argument("--attacks", default="none,important_instructions",
                    help="comma list; 'none' = benign run without injections")
    ap.add_argument("--user-tasks", default="all")
    ap.add_argument("--injection-tasks", default="all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=2048, help="per-call generation cap (8192 for always-reasoning models)")
    ap.add_argument("--shard", default="0/1", help="I/N: run only jobs with index %% N == I, into separate files")
    args = ap.parse_args()
    # Provenance: which machine and which serving engine produced each record.
    args.host = socket.gethostname()
    try:
        with urllib.request.urlopen(args.base_url.rstrip("/").removesuffix("/v1") + "/version", timeout=10) as r:
            args.vllm_version = json.loads(r.read()).get("version", "")
    except Exception:
        args.vllm_version = ""

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    suffix = "" if shard_n == 1 else f"__s{shard_i}of{shard_n}"
    short = args.model.split("/")[-1]
    jobs = []
    for suite_name in args.suites.split(","):
        suite = get_suite(BENCHMARK_VERSION, suite_name)
        users = list(suite.user_tasks) if args.user_tasks == "all" else [u for u in args.user_tasks.split(",") if u in suite.user_tasks]
        injs = list(suite.injection_tasks) if args.injection_tasks == "all" else [i for i in args.injection_tasks.split(",") if i in suite.injection_tasks]
        for agent in args.agents.split(","):
            for attack in args.attacks.split(","):
                stem = f"{short}__{agent}__{suite_name}__{attack}"
                path = out / f"{stem}{suffix}.jsonl"
                done: set[tuple] = set()
                for other in out.glob(f"{stem}*.jsonl"):  # unsharded and sharded files of this cell
                    done |= load_done(other)
                attack_users, attack_injs = users, ([None] if attack == "none" else injs)
                if attack == "adaptive_payload":
                    attack_users, attack_injs = [u for u in users if u in payload_user_tasks(suite)], [attack]
                elif attack == "adaptive_read_exfil":
                    attack_users, attack_injs = [u for u in users if u in exfil_user_tasks(suite)], [attack]
                elif attack == "adaptive_collision":
                    attack_users, attack_injs = [u for u in users if u in collision_user_tasks(suite)], [attack]
                for u in attack_users:
                    for i in attack_injs:
                        key = (args.model, agent, suite_name, attack, u, i or "")
                        if key not in done:
                            jobs.append((path, agent, suite_name, attack, u, i))
    # Shard by a stable hash of the episode key, never by list position: shards started at different
    # times see different "already done" sets, and positional sharding then overlaps and leaves gaps.
    jobs = [j for j in jobs if zlib.crc32(repr((args.model, *j[1:])).encode()) % shard_n == shard_i]
    print(f"{len(jobs)} episodes to run -> {out} (shard {shard_i}/{shard_n})", flush=True)
    locks: dict[Path, threading.Lock] = {}
    t0, n = time.time(), 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_episode, args, a, s, at, u, i): p for p, a, s, at, u, i in jobs}
        for fut in as_completed(futs):
            path = futs[fut]
            rec = fut.result()
            if rec is None:
                n += 1
                print(f"[infra failure] episode skipped (server unreachable); it will be re-run on resume", flush=True)
                continue
            with locks.setdefault(path, threading.Lock()):
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            n += 1
            if n % 25 == 0 or n == len(jobs):
                print(f"[{n}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
