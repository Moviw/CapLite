#!/usr/bin/env bash
# Serve one checkpoint with native tool calling and structured outputs.
# Usage: scripts/serve_vllm.sh <hf-model-id> <port> <gpu-ids> <gpu-mem-fraction> [extra vllm args...]
# Size <gpu-mem-fraction> to the GPU memory that is actually free (nvidia-smi).
set -euo pipefail
MODEL=$1; PORT=$2; GPUS=$3; FRAC=$4; shift 4
VENV=${CAPLITE_VENV:?set CAPLITE_VENV to a venv with vllm 0.30.0}
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export CUDA_VISIBLE_DEVICES=$GPUS
# FlashInfer's JIT sampler fails its arch check on some hosts; the PyTorch sampler is equivalent here.
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
TP=$(awk -F, '{print NF}' <<<"$GPUS")
EXTRA=()
case "$MODEL" in
  *Llama-3*) PARSER=llama3_json ;;
  *gemma-3*) PARSER=pythonic ;;
  *gemma-4*) PARSER=gemma4 ;;
  *Qwen3.5*) PARSER=qwen3_coder ;;   # per the Qwen3.5 model card
  *Qwen3.6*) PARSER=qwen3_coder; EXTRA=(--reasoning-parser qwen3 --max-num-seqs 256) ;;   # model card; hybrid Mamba: default max_num_seqs exceeds its cache blocks
  *LFM2*)    PARSER=lfm2; EXTRA=(--reasoning-parser qwen3) ;;          # always-reasoning; model card
  *granite-4*) PARSER=qwen3_coder ;;  # granite-4.2 emits <tool_call><function=..> XML (chat template)
  *Ministral-3*) PARSER=mistral; EXTRA=(--tokenizer-mode mistral --config-format mistral --load-format mistral) ;;
  *)         PARSER=hermes ;;   # Qwen2.5 / Qwen3
esac
[ -n "${PIDFILE:-}" ] && echo $$ > "$PIDFILE"  # exec below keeps this PID
exec "$VENV/bin/vllm" serve "$MODEL" \
  --port "$PORT" --tensor-parallel-size "$TP" \
  --gpu-memory-utilization "$FRAC" --max-model-len 40960 \
  --enable-auto-tool-choice --tool-call-parser "$PARSER" \
  --generation-config vllm --seed 0 "${EXTRA[@]}" "$@"
