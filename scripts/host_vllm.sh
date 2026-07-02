#!/usr/bin/env bash
# ============================================================================
# Host the open_cross_rich_v3 NER model with vLLM (OpenAI-compatible server).
#
# Serves the fine-tuned Qwen2.5-1.5B-Instruct + LoRA adapter from run_id
# open_cross_rich_v3 so that scripts/ner_proxy.py (or any OpenAI client) can
# call it.
#
# WHY each flag matters (this is where "all-zeros" output comes from if wrong):
#   --enable-lora + --lora-modules : without these vLLM serves the BARE base
#       model, which was never trained for NER -> empty / garbage output.
#   --tokenizer <adapter> + --chat-template : qwen_ner.py loads the tokenizer
#       AND chat template from the adapter dir (src/qwen_ner.py:142-144). vLLM
#       must use the SAME template, or the prompt the model sees differs from
#       training -> degraded / empty output.
#   --max-lora-rank 16 : adapter was trained with r=16 (adapter_config.json).
#
# Pairing:  this server (port 18001)  <--  scripts/ner_proxy.py (port 18002)
# The proxy's default upstream is http://127.0.0.1:18001, matching PORT below.
# Ports use the 18xxx range to avoid the commonly-occupied 800x ports on the
# shared HPC node.
#
# Usage:
#   bash scripts/host_vllm.sh
#   PORT=18001 GPU_MEM_UTIL=0.30 bash scripts/host_vllm.sh
#
# Client must request the model by the LoRA name (default: open_cross_rich_v3).
# ============================================================================
set -euo pipefail

# --- Resolve repo root (this script lives in <repo>/scripts) ----------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# --- Config (override via env vars) -----------------------------------------
RUN_ID="${RUN_ID:-open_cross_rich_v3}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
ADAPTER_DIR="${ADAPTER_DIR:-${REPO_ROOT}/output/runs/${RUN_ID}/qwen_adapter/best}"
LORA_NAME="${LORA_NAME:-${RUN_ID}}"          # client uses this as `model`
MAX_LORA_RANK="${MAX_LORA_RANK:-16}"         # adapter r=16
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-18001}"                        # matches ner_proxy default upstream (18xxx avoids busy 800x)
DTYPE="${DTYPE:-bfloat16}"                   # H100/L40 native bf16
MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}"       # NER texts short (train: 1024 in + 128 out)
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.30}"         # 1.5B model needs ~6GB; 0.90 over-asks (OOM on shared GPU). Lower to 0.15 if GPU heavily shared.
CHAT_TEMPLATE="${CHAT_TEMPLATE:-${ADAPTER_DIR}/chat_template.jinja}"

# Force direct localhost connections (HPC proxies break loopback).
export no_proxy="localhost,127.0.0.1,0.0.0.0"
export NO_PROXY="localhost,127.0.0.1,0.0.0.0"

# Disable FlashInfer's sampler. It JIT-compiles a CUDA kernel at startup, which
# needs `nvcc` (full CUDA toolkit) - absent on this server (runtime CUDA only),
# so vLLM crashes during warmup with "Could not find nvcc". We decode greedily
# anyway, so the native PyTorch sampler is all we need. Override with
# VLLM_USE_FLASHINFER_SAMPLER=1 if you install the toolkit / load a cuda module.
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

# Disable DeepGEMM for the same reason: it JIT-compiles FP8 GEMM kernels (needs
# nvcc) during warmup and crashes here with "DeepGEMM backend is not available".
# DeepGEMM only matters for FP8 models - this model is bf16, so it's pure
# overhead we can drop. Override with VLLM_USE_DEEP_GEMM=1 if you add a toolkit.
export VLLM_USE_DEEP_GEMM="${VLLM_USE_DEEP_GEMM:-0}"

# --- Pre-flight checks ------------------------------------------------------
echo "============================================================"
echo " vLLM host  -  run_id=${RUN_ID}"
echo "------------------------------------------------------------"
echo " base model     : ${BASE_MODEL}"
echo " adapter (LoRA) : ${ADAPTER_DIR}"
echo " lora name      : ${LORA_NAME}   (clients call model=${LORA_NAME})"
echo " serving on     : http://${HOST}:${PORT}/v1"
echo " dtype          : ${DTYPE}"
echo " max_model_len  : ${MAX_MODEL_LEN}"
echo " chat template  : ${CHAT_TEMPLATE}"
echo "============================================================"

if [[ ! -f "${ADAPTER_DIR}/adapter_model.safetensors" ]]; then
  echo "[ERROR] Adapter not found at: ${ADAPTER_DIR}" >&2
  echo "        Expected adapter_model.safetensors there. Check RUN_ID / path." >&2
  exit 1
fi
if ! command -v vllm >/dev/null 2>&1; then
  echo "[ERROR] 'vllm' not found on PATH. Install it in this env first:" >&2
  echo "        pip install vllm" >&2
  exit 1
fi

CHAT_TEMPLATE_ARG=()
if [[ -f "${CHAT_TEMPLATE}" ]]; then
  CHAT_TEMPLATE_ARG=(--chat-template "${CHAT_TEMPLATE}")
else
  echo "[WARN] chat_template.jinja not found; falling back to base model template."
fi

# --- Launch -----------------------------------------------------------------
# Tokenizer is taken from the adapter dir so the chat template + special tokens
# match exactly what training/eval used (src/qwen_ner.py).
exec vllm serve "${BASE_MODEL}" \
  --tokenizer "${ADAPTER_DIR}" \
  --enable-lora \
  --lora-modules "${LORA_NAME}=${ADAPTER_DIR}" \
  --max-lora-rank "${MAX_LORA_RANK}" \
  --max-loras 1 \
  --dtype "${DTYPE}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --host "${HOST}" \
  --port "${PORT}" \
  "${CHAT_TEMPLATE_ARG[@]}"
