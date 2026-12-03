"""Google Colab(단일 GPU) 런타임 대응 유틸리티.

Google AI Pro 구독(월 200 CCU)에 포함된 Colab 유료 런타임(T4 / L4 / A100 40·80GB / G4)에서
v2 순차 파이프라인을 '소규모 검증·프롬프트 튜닝' 용도로 실행하기 위한 보조 기능을 제공합니다.

- GPU 자동 감지(nvidia-smi: 이름·총 VRAM·Compute Capability) 및 Colab 프로파일 추천
- Google Drive 기반 영속 경로(입력·산출물·체크포인트 DB·스테이징) 환경변수 구성
- 런타임 정보 요약(CCU 절약을 위한 권장 limit 안내)
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Colab 전용 v2 프로파일 이름 (config_v2.V2_PROFILES 와 동기화)
COLAB_PROFILE_T4 = "v2-colab-t4"
COLAB_PROFILE_L4 = "v2-colab-l4"
COLAB_PROFILE_A100_40G = "v2-colab-a100-40g"
COLAB_PROFILE_A100_80G = "v2-colab-a100-80g"
COLAB_AUTO_PROFILE = "v2-colab-auto"

DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/gp-newspaper-ocr"
DEFAULT_LOCAL_HF_CACHE = "/content/hf_cache"


@dataclass(frozen=True)
class GPUInfo:
    """nvidia-smi로 조회한 단일 GPU 정보."""

    name: str
    total_mb: int
    compute_cap: float

    @property
    def total_gb(self) -> float:
        return round(self.total_mb / 1024.0, 1)

    @property
    def supports_bf16(self) -> bool:
        return self.compute_cap >= 8.0

    @property
    def supports_fp8_weights(self) -> bool:
        """vLLM FP8 가중치(Ampere 이상은 Marlin weight-only 경로) 지원 여부."""
        return self.compute_cap >= 8.0


def is_colab_runtime() -> bool:
    """현재 프로세스가 Google Colab 런타임에서 실행 중인지 판별합니다."""
    if os.getenv("COLAB_RELEASE_TAG") or os.getenv("COLAB_GPU") is not None:
        return True
    try:
        import importlib.util

        return importlib.util.find_spec("google.colab") is not None
    except (ImportError, ValueError):
        return False


def parse_gpu_query_output(raw_output: str) -> List[GPUInfo]:
    """`nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits` 출력 파싱."""
    gpus: List[GPUInfo] = []
    for line in (raw_output or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3 or not parts[0]:
            continue
        # GPU 이름에 쉼표가 포함되는 경우를 대비해 뒤에서부터 파싱
        name = ",".join(parts[:-2]).strip()
        try:
            total_mb = int(float(parts[-2]))
        except ValueError:
            total_mb = 0
        try:
            cc = float(parts[-1])
        except ValueError:
            cc = 0.0
        gpus.append(GPUInfo(name=name, total_mb=total_mb, compute_cap=cc))
    return gpus


def detect_gpus(timeout_sec: float = 10.0) -> List[GPUInfo]:
    """로컬 GPU 목록을 조회합니다(nvidia-smi 미설치·실패 시 빈 목록)."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return []
    try:
        res = subprocess.run(
            [nvidia_smi, "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("nvidia-smi query failed: %s", exc)
        return []
    if res.returncode != 0:
        return []
    return parse_gpu_query_output(res.stdout)


def detect_min_compute_capability() -> Optional[float]:
    """감지된 GPU 중 최소 Compute Capability (GPU 없음 → None)."""
    gpus = detect_gpus()
    caps = [g.compute_cap for g in gpus if g.compute_cap > 0]
    return min(caps) if caps else None


def recommend_colab_profile(gpus: Optional[List[GPUInfo]] = None) -> str:
    """감지된 GPU VRAM/아키텍처에 맞는 Colab 단일 GPU v2 프로파일 이름을 반환합니다.

    - 70GB 이상 (A100 80GB, H100, G4 96GB)  -> v2-colab-a100-80g
    - 38GB 이상 (A100 40GB)                 -> v2-colab-a100-40g
    - 22GB 이상 (L4 24GB)                   -> v2-colab-l4
    - 14GB 이상 (T4 16GB)                   -> v2-colab-t4
    """
    gpus = detect_gpus() if gpus is None else gpus
    if not gpus:
        raise RuntimeError(
            "GPU가 감지되지 않았습니다. Colab 메뉴 [런타임] -> [런타임 유형 변경]에서 "
            "GPU(T4/L4/A100)를 선택한 뒤 다시 실행하세요."
        )
    gpu = max(gpus, key=lambda g: g.total_mb)
    if gpu.total_mb >= 70_000:
        return COLAB_PROFILE_A100_80G
    if gpu.total_mb >= 38_000:
        return COLAB_PROFILE_A100_40G
    if gpu.total_mb >= 22_000:
        return COLAB_PROFILE_L4
    if gpu.total_mb >= 14_000:
        return COLAB_PROFILE_T4
    raise RuntimeError(
        f"GPU '{gpu.name}' ({gpu.total_gb}GB)는 v2 파이프라인 최소 요구(16GB)를 충족하지 않습니다."
    )


def resolve_profile_name(profile_name: str) -> str:
    """'v2-colab-auto'(또는 'colab') 요청을 실제 GPU 기반 프로파일 이름으로 해석합니다."""
    key = (profile_name or "").strip().lower()
    if key in (COLAB_AUTO_PROFILE, "colab", "colab-auto", "auto"):
        resolved = recommend_colab_profile()
        logger.info("[v2-colab] Auto-selected profile %s", resolved)
        return resolved
    return profile_name


def configure_colab_environment(
    drive_root: str = DEFAULT_DRIVE_ROOT,
    hf_cache_dir: str = DEFAULT_LOCAL_HF_CACHE,
    local_staging: bool = False,
    overwrite: bool = False,
) -> Dict[str, str]:
    """Drive 영속 경로 기반 환경변수를 구성합니다(반드시 `gp_newspaper_ocr.config` import 전에 호출).

    - 입력/산출물/체크포인트 DB: Google Drive (세션 끊김 후 재접속 시 중단 지점부터 재개)
    - Hugging Face 모델 캐시: 로컬 `/content` 디스크 (Drive 용량·I/O 병목 회피)
    - 스테이징(중간 크롭): 기본 Drive, `local_staging=True`면 `/content` (빠르지만 재개 불가 단계 발생)
    """
    root = Path(drive_root)
    output_dir = root / "output_dataset"
    staging_dir = (
        Path("/content/v2_staging") if local_staging else output_dir / ".v2_staging"
    )
    env_values: Dict[str, str] = {
        "DATASET_INPUT_DIR": str(root / "data" / "input"),
        "DATASET_OUTPUT_DIR": str(output_dir),
        "CHECKPOINT_DB_PATH": str(output_dir / "run_state.sqlite"),
        "V2_STAGING_DIR": str(staging_dir),
        "HF_HOME": str(hf_cache_dir),
        "PIPELINE_VERSION": "v2",
        "V2_PROVIDER": "colab",
        "V2_EXECUTION_MODE": "on_pod",
        "V2_VLLM_ENDPOINTS": "http://127.0.0.1:8000/v1",
        # Colab 런타임 종료는 노트북 셀에서 명시적으로 수행 (CLI 서브프로세스에서는 불가)
        "V2_AUTO_STOP_INSTANCE": "false",
    }
    applied: Dict[str, str] = {}
    for key, value in env_values.items():
        if overwrite or not os.environ.get(key):
            os.environ[key] = value
        applied[key] = os.environ[key]

    for key in ("DATASET_INPUT_DIR", "DATASET_OUTPUT_DIR", "V2_STAGING_DIR", "HF_HOME"):
        Path(applied[key]).mkdir(parents=True, exist_ok=True)
    return applied


def estimate_pages_per_ccu_budget(profile_name: str, ccu_budget: float = 200.0) -> Dict[str, float]:
    """2026년 커뮤니티 실측 CCU 소모율 기준 대략적인 처리 가능 지면 수를 추정합니다(참고용).

    시간당 CCU 소모(근사): T4≈1.2, L4≈1.7, A100-40G≈5.5, A100-80G/G4≈7.5
    지면당 소요(근사, 모델 로딩 제외): T4≈6분, L4≈3.5분, A100-40G≈1.5분, A100-80G≈1.2분
    """
    table = {
        COLAB_PROFILE_T4: (1.2, 6.0),
        COLAB_PROFILE_L4: (1.7, 3.5),
        COLAB_PROFILE_A100_40G: (5.5, 1.5),
        COLAB_PROFILE_A100_80G: (7.5, 1.2),
    }
    ccu_per_hour, minutes_per_page = table.get(profile_name, (1.7, 3.5))
    hours = ccu_budget / ccu_per_hour
    pages = hours * 60.0 / minutes_per_page
    return {
        "ccu_per_hour": ccu_per_hour,
        "minutes_per_page": minutes_per_page,
        "gpu_hours": round(hours, 1),
        "approx_pages": float(int(pages)),
    }


def colab_runtime_summary() -> Dict[str, object]:
    """현재 런타임의 Colab 여부, GPU, 추천 프로파일, CCU 예산 추정치를 요약합니다."""
    gpus = detect_gpus()
    summary: Dict[str, object] = {
        "is_colab": is_colab_runtime(),
        "gpus": [
            {"name": g.name, "vram_gb": g.total_gb, "compute_cap": g.compute_cap, "bf16": g.supports_bf16}
            for g in gpus
        ],
    }
    try:
        profile = recommend_colab_profile(gpus)
        summary["recommended_profile"] = profile
        summary["ccu_estimate_200"] = estimate_pages_per_ccu_budget(profile, 200.0)
    except RuntimeError as exc:
        summary["recommended_profile"] = None
        summary["error"] = str(exc)
    return summary
