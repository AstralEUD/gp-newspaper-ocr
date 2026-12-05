#!/usr/bin/env bash
set -euo pipefail

# Remote 2x H100 deployment script for gp-newspaper-ocr v2 (Runpod / Vast.ai / Thunder Compute)

PROFILE="v2-100k"
PHASE="all"
PROVIDER=""
LIMIT=""
PREFETCH_ONLY="false"
AUTO_STOP="true"
COMMERCIAL="false"
SKIP_INSTALL="false"

usage() {
  cat <<'EOF'
Usage: deploy_remote_gpu.sh [OPTIONS]

Options:
  --profile <name>    v2-100k | v2-50k | v2-flash-next | v2-commercial | v2-24g | v2-colab-auto | v2-colab-t4 | v2-colab-l4 | v2-colab-a100-40g | v2-colab-a100-80g (default: v2-100k)
  --phase <phase>     all | 1a | 1b | 2a | 2b | 3 (default: all)
  --provider <name>   runpod | vastai | thunder | colab | local (auto-detected from env if omitted)
  --limit <N>         Maximum number of pages to process
  --prefetch-only     Download Hugging Face model weights to HF_HOME and exit
  --commercial        Force commercial-safe verifier model swap (HyperCLOVAX-SEED-Think-32B)
  --no-auto-stop      Do not auto-stop the cloud GPU instance after completion
  --skip-install      Skip pip dependency installation
  -h, --help          Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      PROFILE="${2:?--profile requires a value}"
      shift 2
      ;;
    --phase)
      PHASE="${2:?--phase requires a value}"
      shift 2
      ;;
    --provider)
      PROVIDER="${2:?--provider requires a value}"
      shift 2
      ;;
    --limit)
      LIMIT="${2:?--limit requires a value}"
      shift 2
      ;;
    --prefetch-only)
      PREFETCH_ONLY="true"
      shift
      ;;
    --commercial)
      COMMERCIAL="true"
      shift
      ;;
    --no-auto-stop)
      AUTO_STOP="false"
      shift
      ;;
    --skip-install)
      SKIP_INSTALL="true"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[error] Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "${PROFILE}" in
  v2-100k|v2-50k|v2-flash-next|v2-commercial|v2-24g|v2-colab-auto|v2-colab-t4|v2-colab-l4|v2-colab-a100-40g|v2-colab-a100-80g) ;;
  *)
    echo "[error] Invalid --profile '${PROFILE}'." >&2
    exit 2
    ;;
esac

case "${PHASE}" in
  all|1a|1b|2a|2b|3) ;;
  *)
    echo "[error] Invalid --phase '${PHASE}'. Expected: all | 1a | 1b | 2a | 2b | 3" >&2
    exit 2
    ;;
esac

if [[ -z "${PROVIDER}" ]]; then
  if [[ -n "${RUNPOD_POD_ID:-}" ]]; then
    PROVIDER="runpod"
  elif [[ -n "${VAST_INSTANCE_ID:-}" ]]; then
    PROVIDER="vastai"
  elif [[ -n "${THUNDER_INSTANCE_ID:-}" ]]; then
    PROVIDER="thunder"
  elif [[ -n "${COLAB_RELEASE_TAG:-}" || -n "${COLAB_GPU:-}" ]]; then
    PROVIDER="colab"
  else
    PROVIDER="runpod"
  fi
fi

# Persistent workspace & Hugging Face cache paths
if [[ "${PROVIDER}" == "colab" ]]; then
  export WORKSPACE_DIR="${WORKSPACE_DIR:-/content/drive/MyDrive/gp-newspaper-ocr}"
  export HF_HOME="${HF_HOME:-/content/hf_cache}"
  export LOG_DIR="${LOG_DIR:-/content/gp_ocr_logs}"
else
  export WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace/gp-newspaper-ocr}"
  export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
  export LOG_DIR="${LOG_DIR:-/workspace/gp_ocr_logs}"
fi
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"

mkdir -p "${WORKSPACE_DIR}" "${HF_HOME}" "${HUGGINGFACE_HUB_CACHE}" "${LOG_DIR}"
mkdir -p "${WORKSPACE_DIR}/data/input" "${WORKSPACE_DIR}/output_dataset/.v2_staging"

TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_FILE="${LOG_DIR}/deploy_${PROFILE}_${PHASE}_${TIMESTAMP}.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "============================================================"
echo "[v2-deploy] Timestamp  : ${TIMESTAMP}"
echo "[v2-deploy] Profile    : ${PROFILE} (commercial=${COMMERCIAL})"
echo "[v2-deploy] Phase      : ${PHASE}"
echo "[v2-deploy] Provider   : ${PROVIDER}"
echo "[v2-deploy] Workspace  : ${WORKSPACE_DIR}"
echo "[v2-deploy] HF_HOME    : ${HF_HOME}"
echo "[v2-deploy] Log file   : ${LOG_FILE}"
echo "============================================================"

# 1. Validate GPU availability
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[error] nvidia-smi not found. A CUDA GPU environment is required." >&2
  exit 1
fi

echo "[v2-deploy] Checking NVIDIA GPUs via nvidia-smi..."
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader
GPU_COUNT="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')"
case "${PROFILE}" in
  v2-24g|v2-colab-*) ;;
  *)
    if [[ "${GPU_COUNT}" -lt 2 ]]; then
      echo "[warn] Detected ${GPU_COUNT} GPU(s); dual-GPU DP=2/TP=2 layout expects 2 GPUs (or use --profile v2-24g / v2-colab-auto for 1 GPU)." >&2
    fi
    ;;
esac

df -h "${WORKSPACE_DIR}" "${HF_HOME}" || true

# Resolve Python interpreter
PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
  if [[ -x "${WORKSPACE_DIR}/.venv/bin/python" ]]; then
    PYTHON_BIN="${WORKSPACE_DIR}/.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  else
    echo "[error] Python 3 interpreter not found." >&2
    exit 1
  fi
fi
echo "[v2-deploy] Python     : ${PYTHON_BIN}"

# 2. Install required runtime dependencies
if [[ "${SKIP_INSTALL}" != "true" ]]; then
  if command -v apt-get >/dev/null 2>&1; then
    echo "[v2-deploy] Ensuring zstd and Korean/CJK SoM fonts via apt-get..."
    apt-get update -qq || true
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq zstd fonts-dejavu-core || true
    if ! DEBIAN_FRONTEND=noninteractive apt-get install -y -qq fonts-nanum; then
      echo "[v2-deploy] WARNING: fonts-nanum install failed; falling back to fonts-dejavu-core."
      DEBIAN_FRONTEND=noninteractive apt-get install -y -qq fonts-dejavu-core || true
    fi
  fi
  echo "[v2-deploy] Installing v2 GPU runtime dependencies..."
  "${PYTHON_BIN}" -m pip install --upgrade pip
  "${PYTHON_BIN}" -m pip install \
    "vllm>=0.34.0" \
    "transformers>=5.25.0" \
    "torchvision" \
    "opencv-python-headless" \
    "safetensors" \
    "accelerate" \
    "zstandard" \
    "huggingface_hub" \
    "starlette" \
    "uvicorn"
  "${PYTHON_BIN}" -c "from transformers import PPDocLayoutV4ForObjectDetection, AutoImageProcessor; print('[v2-deploy] PP-DocLayoutV4 transformers support OK')" || \
    echo "[v2-deploy] WARNING: installed transformers lacks PP-DocLayoutV4 classes; Stage 1-A will fall back to rule-line detector. Use transformers>=5.25.0."
  if [[ -f "${WORKSPACE_DIR}/pyproject.toml" ]]; then
    echo "[v2-deploy] Installing gp-newspaper-ocr package from ${WORKSPACE_DIR}..."
    "${PYTHON_BIN}" -m pip install --upgrade-strategy only-if-needed -e "${WORKSPACE_DIR}"
  fi
else
  echo "[v2-deploy] Skipping dependency installation (--skip-install)."
fi

# 3. Pre-download selected profile's Hugging Face model repos into HF_HOME
resolve_profile_repos() {
  local profile="$1"
  local commercial="$2"
  local repos=()

  # Single source of truth: prefer Python profile definition when the package is importable.
  if [[ -n "${PYTHON_BIN:-}" ]]; then
    local py_repos=""
    if py_repos="$(PYTHONPATH="${WORKSPACE_DIR}/src:${PYTHONPATH:-}" "${PYTHON_BIN}" - "$profile" "$commercial" <<'PY'
import sys
from gp_newspaper_ocr.v2.config_v2 import get_v2_profile
prof = get_v2_profile(sys.argv[1], commercial_license=(sys.argv[2].lower() == "true"))
for repo in prof.all_repo_ids():
    print(repo)
PY
)" 2>/dev/null; then
      if [[ -n "${py_repos}" ]]; then
        printf '%s\n' "${py_repos}" | awk '!seen[$0]++'
        return 0
      fi
    fi
  fi

  # Fallback: static case table when Python or the module is unavailable.
  case "${profile}" in
    v2-50k)
      repos=(
        "PaddlePaddle/PP-DocLayoutV4_safetensors"
        "Qwen/Qwen4-35B-A3B-FP8"
        "PaddlePaddle/PaddleOCR-VL-1.8"
        "LGAI-EXAONE/EXAONE-4.5-33B-FP8"
      )
      ;;
    v2-100k)
      repos=(
        "PaddlePaddle/PP-DocLayoutV4_safetensors"
        "Qwen/Qwen4-35B-A3B-FP8"
        "PaddlePaddle/PaddleOCR-VL-1.8"
        "LGAI-EXAONE/EXAONE-4.5-33B"
      )
      ;;
    v2-flash-next)
      repos=(
        "PaddlePaddle/PP-DocLayoutV4_safetensors"
        "Qwen/Qwen3.8-Flash-Next-FP8"
        "PaddlePaddle/PaddleOCR-VL-1.8"
        "LGAI-EXAONE/EXAONE-4.5-33B"
      )
      ;;
    v2-commercial)
      repos=(
        "PaddlePaddle/PP-DocLayoutV4_safetensors"
        "Qwen/Qwen4-35B-A3B-FP8"
        "PaddlePaddle/PaddleOCR-VL-1.8"
        "naver-hyperclovax/HyperCLOVAX-SEED-Think-32B"
      )
      ;;
    v2-24g|v2-colab-l4)
      repos=(
        "PaddlePaddle/PP-DocLayoutV4_safetensors"
        "Qwen/Qwen3.5-9B"
        "PaddlePaddle/PaddleOCR-VL-1.8"
      )
      ;;
    v2-colab-t4)
      repos=(
        "PaddlePaddle/PP-DocLayoutV4_safetensors"
        "Qwen/Qwen3.5-4B"
        "PaddlePaddle/PaddleOCR-VL-1.8"
      )
      ;;
    v2-colab-a100-40g)
      repos=(
        "PaddlePaddle/PP-DocLayoutV4_safetensors"
        "Qwen/Qwen3.8-27B-FP8"
        "PaddlePaddle/PaddleOCR-VL-1.8"
        "Qwen/Qwen3.5-9B"
      )
      ;;
    v2-colab-a100-80g)
      repos=(
        "PaddlePaddle/PP-DocLayoutV4_safetensors"
        "Qwen/Qwen3.8-27B"
        "PaddlePaddle/PaddleOCR-VL-1.8"
        "LGAI-EXAONE/EXAONE-4.5-33B"
      )
      ;;
    v2-colab-auto)
      PYTHONPATH="${WORKSPACE_DIR}/src:${PYTHONPATH:-}" "${PYTHON_BIN}" - "$profile" "$commercial" <<'PY'
import sys
from gp_newspaper_ocr.v2.config_v2 import get_v2_profile
prof = get_v2_profile(sys.argv[1], commercial_license=(sys.argv[2].lower() == "true"))
for repo in prof.all_repo_ids():
    print(repo)
PY
      return 0
      ;;
  esac

  if [[ "${commercial}" == "true" ]]; then
    local updated=()
    local r
    for r in "${repos[@]}"; do
      if [[ "${r}" == *"EXAONE-4.5-33B"* ]]; then
        updated+=("naver-hyperclovax/HyperCLOVAX-SEED-Think-32B")
      else
        updated+=("${r}")
      fi
    done
    repos=("${updated[@]}")
  fi

  printf '%s\n' "${repos[@]}" | awk '!seen[$0]++'
}

echo "[v2-deploy] Pre-downloading Hugging Face models for profile '${PROFILE}' into ${HF_HOME}..."
mapfile -t MODEL_REPOS < <(resolve_profile_repos "${PROFILE}" "${COMMERCIAL}")

for repo_id in "${MODEL_REPOS[@]}"; do
  echo "[v2-deploy] Fetching ${repo_id}..."
  "${PYTHON_BIN}" - "$repo_id" <<'PY'
import os
import sys
from huggingface_hub import snapshot_download

repo_id = sys.argv[1]
token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
local_path = snapshot_download(
    repo_id=repo_id,
    token=token,
)
print(f"[hf-cache] Ready: {repo_id} -> {local_path}")
PY
done

if [[ "${PREFETCH_ONLY}" == "true" ]]; then
  echo "[v2-deploy] Prefetch completed (--prefetch-only). Exiting cleanly."
  exit 0
fi

# 4. Configure dataset paths & launch sequential v2 pipeline
export PIPELINE_VERSION="v2"
export V2_PROFILE="${PROFILE}"
export V2_PROVIDER="${PROVIDER}"
export V2_EXECUTION_MODE="${V2_EXECUTION_MODE:-on_pod}"
export DATASET_INPUT_DIR="${DATASET_INPUT_DIR:-${WORKSPACE_DIR}/data/input}"
export DATASET_OUTPUT_DIR="${DATASET_OUTPUT_DIR:-${WORKSPACE_DIR}/output_dataset}"
export CHECKPOINT_DB_PATH="${CHECKPOINT_DB_PATH:-${DATASET_OUTPUT_DIR}/run_state.sqlite}"
export V2_STAGING_DIR="${V2_STAGING_DIR:-${DATASET_OUTPUT_DIR}/.v2_staging}"

RUN_ARGS=(
  run-v2
  --profile "${PROFILE}"
  --phase "${PHASE}"
  --provider "${PROVIDER}"
  --real-stage1a
)

if [[ "${AUTO_STOP}" == "true" ]]; then
  RUN_ARGS+=(--auto-stop)
else
  RUN_ARGS+=(--no-auto-stop)
fi

if [[ "${COMMERCIAL}" == "true" ]]; then
  RUN_ARGS+=(--commercial)
fi

if [[ -n "${LIMIT}" ]]; then
  RUN_ARGS+=(--limit "${LIMIT}")
fi

cd "${WORKSPACE_DIR}"
echo "[v2-deploy] Scanning input directory (${DATASET_INPUT_DIR}) into SQLite DB..."
if command -v newspaper-ocr >/dev/null 2>&1; then
  newspaper-ocr scan --dir "${DATASET_INPUT_DIR}" || true
  echo "[v2-deploy] Launching: newspaper-ocr ${RUN_ARGS[*]}"
  newspaper-ocr "${RUN_ARGS[@]}"
else
  PYTHONPATH="${WORKSPACE_DIR}/src:${PYTHONPATH:-}" "${PYTHON_BIN}" -m gp_newspaper_ocr.cli scan --dir "${DATASET_INPUT_DIR}" || true
  echo "[v2-deploy] Launching: newspaper-ocr ${RUN_ARGS[*]}"
  PYTHONPATH="${WORKSPACE_DIR}/src:${PYTHONPATH:-}" "${PYTHON_BIN}" -m gp_newspaper_ocr.cli "${RUN_ARGS[@]}"
fi

echo "[v2-deploy] Completed successfully."
