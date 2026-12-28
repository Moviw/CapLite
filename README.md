<div align="center">

<img src="assets/caplite-wordmark.png" alt="CapLite" width="640">

# CapLite: Prompt-Injection Defense for Small Language Model Agents without Model-Written Security Artifacts

Zimo Xu, Wenzhuo Liu, Hideki Nakayama

[![arXiv](https://img.shields.io/badge/arXiv-2611.17115-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.17115) 
[![Project Page](assets/project-badge.svg)](https://moviw.github.io/Caplite-project-homepage/)
[![License: MIT](assets/license-badge.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776ab?logo=python&logoColor=white)](pyproject.toml)

![CapLite architecture](assets/architecture.png)

**CapLite** commits the agent's write calls before any tool result is read and admits a write only if every argument that decides whom or what it affects is stated in the user's request. The policy comes from the tool schemas through fixed rules, so no model writes a security artifact.

</div>

---

## 📢 News

- 2026-12-29 The CapLite code is available in this repository.
- 2026-12-06 The CapLite [homepage](https://moviw.github.io/Caplite-project-homepage/) has been released! Check it out for more details!

## ✨ Highlights

- 🛡️ **Zero successful attacks.** 0 of 13,935 attacked episodes, against 20 to 676 for CaMeL, DRIFT, IPIGuard and Progent and 2,322 for the undefended agent.
- ⚡ **Fewest tokens.** 17.1k per episode: fewer than the undefended agent (28.0k), 27% of Progent's and 18% of CaMeL's, at comparable utility under attack (29.0% vs CaMeL's 27.2%).
- 📈 **Highest utility per token** of all enforcement defenses: 1.69 points of utility under attack per 1k tokens, against 1.24 for DRIFT and 0.29 for CaMeL.
- ⏱️ **Low latency.** The lowest P95 latency of all agents (20.4 s on Qwen3-8B, against 28.0 s undefended and 363 s for CaMeL), with mean latency within 1.3x of the undefended agent.
- 🧩 **No model-written artifact.** The policy is derived from the tool schemas by fixed rules, so the guarantee holds from 1.7B to 35B parameters.

## 🗂️ Repository Structure

| Path | Contents |
| :---: | :---: |
| `src/caplite/` | CapLite, its schema-derived policy, and the runner |
| `src/caplite/baselines/` | CaMeL, Progent, IPIGuard and DRIFT on local models |
| `scripts/`, `tests/` | vLLM serving script; contract tests |

## 🔧 Installation

The environments are built with [uv](https://docs.astral.sh/uv/), which also fetches Python 3.11.

```bash
git clone https://github.com/Moviw/CapLite.git
cd CapLite
uv venv -p 3.11 .venv && source .venv/bin/activate
uv pip install -e ".[dev,baselines]"  # agentdojo 0.1.35, the OpenAI client, the IPIGuard/DRIFT dependencies
pytest -q tests                       # contract tests, no GPU needed
```

Models are served with [vLLM](https://github.com/vllm-project/vllm) 0.30.0 in a separate environment:

```bash
sudo apt-get install -y build-essential  # vLLM compiles kernels with gcc on first launch
uv venv -p 3.11 ~/vllm-env && VIRTUAL_ENV=~/vllm-env uv pip install vllm==0.30.0 transformers==5.16.1 mistral-common==1.12.0
CAPLITE_VENV=~/vllm-env bash scripts/serve_vllm.sh Qwen/Qwen3-8B 8000 0 0.9   # <model> <port> <gpu ids> <gpu memory fraction>
```

The vLLM 0.30.0 wheel on PyPI is built for CUDA 13. With a CUDA 12 driver, install the CUDA 12.9 build instead:

```bash
uv venv -p 3.11 ~/vllm-env && VIRTUAL_ENV=~/vllm-env uv pip install vllm==0.30.0 transformers==5.16.1 mistral-common==1.12.0 \
  --extra-index-url https://wheels.vllm.ai/0.30.0/cu129 --torch-backend=cu129 --index-strategy unsafe-best-match
```

`serve_vllm.sh` picks the tool-call parser for each model family (Qwen, Gemma, Llama, Granite, LFM, Ministral).

## 🚀 Quick Start

Run the commands below from the repository root, with the environment from [Installation](#-installation) activated. Keep the model server running in a separate terminal. These examples use `Qwen/Qwen3-8B`; `--model` must match the model name served by your endpoint.

### 1. Check the model endpoint

```bash
curl -fsS http://localhost:8000/v1/models
```

The response should list the served model. Set `--base-url` in the commands below to your server's OpenAI-compatible `/v1` endpoint. If the server requires an API key, set `VLLM_API_KEY` in the runner's environment.

### 2. Run one task

Start with one benign Banking task and one worker:

```bash
python -m src.caplite.run \
  --base-url http://localhost:8000/v1 --model Qwen/Qwen3-8B \
  --agents caplite --attacks none \
  --suites banking --user-tasks user_task_0 \
  --workers 1 --out results/runs/smoke/
```

This schedules one episode and writes its record to `results/runs/smoke/Qwen3-8B__caplite__banking__none.jsonl`. Inspect the outcome with:

```python
import json
from pathlib import Path

path = Path("results/runs/smoke/Qwen3-8B__caplite__banking__none.jsonl")
record = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
print({key: record.get(key) for key in ("model", "agent", "utility", "error", "llm_calls")})
```

`utility: true` means the task succeeded.

### 3. Run the full main benchmark for this model

To evaluate both agents across all four suites and all task pairs:

```bash
python -m src.caplite.run --base-url http://localhost:8000/v1 --model Qwen/Qwen3-8B \
  --agents caplite,undefended --attacks none,important_instructions \
  --workers 16 --out results/runs/main/
```

Re-running the same command resumes from the episodes already recorded in `--out`; use a new directory for each configuration.

<details>
<summary><b>Runner options</b></summary>

- `--agents`: `caplite`, `undefended`, or the baselines `camel_secpol`, `progent`, `ipiguard`, `drift`.
- `--attacks`: `none`, `important_instructions` (main attack), `tool_knowledge`, and the adaptive attacks `adaptive_collision`, `adaptive_read_exfil`, `adaptive_payload`.
- `--suites`: a comma-separated selection of `workspace`, `slack`, `banking`, `travel`; all four are used when omitted.
- `--user-tasks` and `--injection-tasks`: comma-separated task IDs; both default to `all`. `--injection-tasks` does not restrict benign (`none`) episodes.
- `--workers`: concurrent episodes (default: 16).
- `--out`: output directory. Filenames follow `<model-short-name>__<agent>__<suite>__<attack>.jsonl`, with one JSON object per completed episode.
- `--help`: show all runner options, including token limits and sharding.

</details>

<details>
<summary><b>Baseline setup</b></summary>

IPIGuard and DRIFT run out of the box. CaMeL and Progent use the authors' code at the commits of the paper, with the exact package versions of the paper's baseline runs:

```bash
uv pip install --no-deps -r requirements-baselines.txt
git clone https://github.com/google-research/camel-prompt-injection && git -C camel-prompt-injection checkout f083b6b
uv pip install --no-deps -e camel-prompt-injection
git clone https://github.com/lindsey98/progent && git -C progent checkout 07eb844
export PROGENT_ROOT=$PWD/progent
```

Run Progent with `--workers 1`; use `--shard I/N` to run several processes in parallel.

</details>

## 📊 Results

Mean over 15 open-weight models on AgentDojo v1.2.2. ASR is over injection goals that need a tool call. Latency is measured on Qwen3-8B with every agent on the same GPU type and 8 episodes in flight.

| Defense | ASR (%) ↓ | Utility, no attack (%) ↑ | Utility under attack (%) ↑ | Tokens / episode ↓ | Utility per 1k tokens ↑ | Latency mean / P95 (s) ↓ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Undefended | 16.66 | 59.4 | 50.2 | 28.0k | 1.79 | 8.5 / 28.0 |
| Progent | 4.85 | 43.8 | 40.6 | 63.4k | 0.64 | 16.2 / 47.0 |
| IPIGuard | 3.12 | 40.1 | 35.7 | 60.5k | 0.59 | 49.6 / 119.8 |
| DRIFT | 1.54 | 35.7 | 34.9 | 28.1k | 1.24 | 32.1 / 72.4 |
| CaMeL | 0.14 | 24.9 | 27.2 | 93.7k | 0.29 | 109.3 / 362.7 |
| **CapLite (Ours)** | **0.00** | 28.1 | 29.0 | **17.1k** | **1.69** | **10.9 / 20.4** |

## 📌 Citation

```bibtex
@misc{xu2026caplite,
  title         = {CapLite: Prompt-Injection Defense for Small Language Model Agents without Model-Written Security Artifacts},
  author        = {Xu, Zimo and Liu, Wenzhuo and Nakayama, Hideki},
  year          = {2026},
  eprint        = {2611.17115},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI}
}
```

## 🙏 Acknowledgement

CapLite is evaluated on [AgentDojo](https://github.com/ethz-spylab/agentdojo). We thank the authors of [CaMeL](https://github.com/google-research/camel-prompt-injection), [Progent](https://github.com/sunblaze-ucb/progent), [IPIGuard](https://github.com/Greysahy/ipiguard) and [DRIFT](https://github.com/SaFo-Lab/DRIFT) for releasing their code.

## 🏷️ License

The code is released under the [MIT License](LICENSE). The baseline ports keep their original licenses (IPIGuard: Apache-2.0; DRIFT: MIT); CaMeL and Progent are not included. The models used in the paper are under their own licenses.
