"""AI 모델 · API 키 · 파이프라인 설정을 직관적으로 관리하는 UI 패널 및 설정 영속화 헬퍼."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import streamlit as st

from gp_newspaper_ocr.config import (
    DEFAULT_LOCAL_LLM_MODEL,
    DEFAULT_OPENROUTER_VLM_MODEL,
    DEFAULT_PDF_ROUTING_MODEL,
    DEFAULT_REOCR_MODEL,
    DEFAULT_STAGE2_MODEL,
    DEFAULT_VISUAL_GROUNDING_MODEL,
    DEFAULT_VLM_MODEL,
    EXAONE_REASONING_EFFORTS,
    OPENROUTER_DEFAULT_BASE_URL,
    OPENROUTER_MODEL_PREFIX,
    OPENROUTER_VERIFIER_MODEL_OPTIONS,
    OPENROUTER_VLM_MODEL_OPTIONS,
    REOCR_MODES,
    REOCR_MODEL_OPTIONS,
    SERVICE_TIER_OPTIONS,
    V2_EXECUTION_MODES,
    V2_PROFILES,
    V2_PROVIDERS,
    VERIFIER_MODEL_OPTIONS,
    VLM_MEDIA_RESOLUTIONS,
    VLM_MODEL_OPTIONS,
    VLM_THINKING_LEVELS,
    has_vlm_credentials,
    is_openrouter_model,
    parse_openrouter_model_id,
    settings,
)
from gp_newspaper_ocr.engine.gemini_client import GeminiVisionEngine
from gp_newspaper_ocr.engine.local_llm import is_local_model
from gp_newspaper_ocr.engine.openrouter import check_openrouter_health
from gp_newspaper_ocr.engine.verifier import AITextVerifier, is_exaone_model

_CUSTOM_OR_SENTINEL = "__custom_openrouter__"
_PIPELINE_VERSION_OPTIONS = ["v1", "v2"]

_MODEL_DISPLAY_LABELS: Dict[str, str] = {
    "gemini-4-hydrogen": "Gemini 4 Hydrogen (최고 정밀도 · 기본 권장)",
    "gemini-4-argon": "Gemini 4 Argon (균형형)",
    "gemini-4-neon": "Gemini 4 Neon (경량)",
    "gemini-4-carbon": "Gemini 4 Carbon (초경량)",
    "gemini-3.8-flash": "Gemini 3.8 Flash (고속 · 저비용)",
    "gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite (초고속)",
    "openrouter/tencent/hy4": "OpenRouter · Tencent Hy4 (tencent/hy4 · 추천)",
    "openrouter/tencent/hy4-flash": "OpenRouter · Tencent Hy4 Flash (tencent/hy4-flash · 고속·저비용)",
    "openrouter/google/gemini-4-hydrogen": "OpenRouter · Gemini 4 Hydrogen",
    "openrouter/google/gemini-4-argon": "OpenRouter · Gemini 4 Argon",
    "openrouter/google/gemini-3.8-flash": "OpenRouter · Gemini 3.8 Flash (고속 · 저비용)",
    "openrouter/google/gemini-3.5-flash-lite": "OpenRouter · Gemini 3.5 Flash-Lite",
    "openrouter/anthropic/claude-sonnet-4": "OpenRouter · Claude Sonnet 4",
    "openrouter/openai/gpt-4.1": "OpenRouter · GPT-4.1",
    "openrouter/openai/gpt-4.1-mini": "OpenRouter · GPT-4.1 Mini",
    "openrouter/qwen/qwen2.5-vl-72b-instruct": "OpenRouter · Qwen 2.5 VL 72B",
    "openrouter/deepseek/deepseek-chat-v3-0324": "OpenRouter · DeepSeek V3",
    "ollama/gemma4:12b-it-qat": "🖥️ 로컬 GPU · Gemma 4 12B (무료 · 기본값)",
    "k-exaone_v2.5": "🆓 LG K-EXAONE 2.5 (무료 클라우드)",
    "mock-simulation": "🧪 Mock 시뮬레이션 (오프라인 테스트)",
    "mock": "🧪 Mock 시뮬레이션 (오프라인 테스트)",
}


def format_model_label(model_id: str) -> str:
    """모델 ID를 사용자 친화적인 한글 설명(hy4 별칭 포함)으로 변환합니다."""
    if model_id == _CUSTOM_OR_SENTINEL:
        return "✏️ OpenRouter 모델 슬러그 직접 입력..."
    if model_id in _MODEL_DISPLAY_LABELS:
        return _MODEL_DISPLAY_LABELS[model_id]
    if is_openrouter_model(model_id):
        return f"🟣 OpenRouter · {parse_openrouter_model_id(model_id)}"
    if is_local_model(model_id):
        return f"🖥️ 로컬 GPU · {model_id}"
    return model_id


def normalize_openrouter_slug(raw_slug: str) -> str:
    """직접 입력된 OpenRouter 모델 문자열을 'openrouter/...' 형식으로 정규화합니다."""
    s = (raw_slug or "").strip()
    if not s:
        return DEFAULT_OPENROUTER_VLM_MODEL
    if s.lower().startswith(OPENROUTER_MODEL_PREFIX):
        return f"{OPENROUTER_MODEL_PREFIX}{s[len(OPENROUTER_MODEL_PREFIX):].strip()}"
    return f"{OPENROUTER_MODEL_PREFIX}{s}"


def get_current_ai_config() -> Dict[str, Any]:
    """세션 상태(없으면 전역 settings)에서 현재 AI 엔진 설정을 조회합니다."""
    if "custom_workers" not in st.session_state:
        st.session_state["custom_workers"] = settings.max_concurrent_workers

    return {
        "gemini_api_key": st.session_state.get("custom_gemini_api_key", settings.gemini_api_key),
        "openrouter_api_key": st.session_state.get("custom_openrouter_api_key", settings.openrouter_api_key),
        "openrouter_base_url": st.session_state.get("custom_openrouter_base_url", settings.openrouter_base_url),
        "exaone_api_key": st.session_state.get("custom_exaone_api_key", settings.exaone_api_key),
        "model": st.session_state.get("custom_model", settings.default_model),
        "verifier_model": st.session_state.get("custom_verifier_model", settings.verifier_model),
        "verifier_fallback_model": st.session_state.get(
            "custom_verifier_fallback_model", settings.verifier_fallback_model
        ),
        "enable_ai_verification": bool(
            st.session_state.get("custom_enable_ai_verification", settings.enable_ai_verification)
        ),
        "stage2_model": st.session_state.get("custom_stage2_model", settings.stage2_model),
        "visual_grounding_model": st.session_state.get(
            "custom_visual_grounding_model", settings.visual_grounding_model
        ),
        "enable_two_stage_grounding": bool(
            st.session_state.get("custom_two_stage_grounding", settings.enable_two_stage_grounding)
        ),
        "enable_crop_stage2": bool(
            st.session_state.get("custom_crop_stage2", getattr(settings, "enable_crop_stage2", True))
        ),
        "thinking_level": st.session_state.get("custom_thinking_level", settings.vlm_thinking_level),
        "media_resolution": st.session_state.get("custom_media_resolution", settings.vlm_media_resolution),
        "service_tier": st.session_state.get("custom_service_tier", settings.service_tier),
        "reocr_mode": st.session_state.get("custom_reocr_mode", settings.reocr_mode),
        "reocr_model": st.session_state.get("custom_reocr_model", settings.reocr_model),
        "exaone_effort": st.session_state.get("custom_exaone_effort", settings.exaone_reasoning_effort),
        "auto_route_pdf": bool(
            st.session_state.get("custom_auto_route_pdf", settings.auto_route_pdf_to_flash)
        ),
        "pdf_routing_model": st.session_state.get("custom_pdf_routing_model", settings.pdf_routing_model),
        "workers": int(st.session_state["custom_workers"]),
        "padding_ratio": float(st.session_state.get("custom_padding_ratio", settings.padding_ratio)),
        "max_retries": int(st.session_state.get("custom_max_retries", settings.max_retries)),
        "price_in": float(st.session_state.get("custom_price_input_per_1m", settings.price_input_per_1m)),
        "price_out": float(st.session_state.get("custom_price_output_per_1m", settings.price_output_per_1m)),
        "custom_sys_prompt": st.session_state.get("custom_system_instruction", "") or "",
        "custom_ver_prompt": st.session_state.get("custom_verifier_prompt", "") or "",
        "pipeline_version": (
            lambda raw_v: raw_v if raw_v in _PIPELINE_VERSION_OPTIONS else "v1"
        )(str(st.session_state.get("custom_pipeline_version", settings.pipeline_version) or "v1").strip().lower()),
        "v2_profile": st.session_state.get("custom_v2_profile", settings.v2_profile),
        "v2_provider": st.session_state.get("custom_v2_provider", settings.v2_provider),
        "v2_execution_mode": st.session_state.get("custom_v2_execution_mode", settings.v2_execution_mode),
        "v2_vllm_endpoints": st.session_state.get("custom_v2_vllm_endpoints", settings.v2_vllm_endpoints),
        "v2_staging_dir": str(st.session_state.get("custom_v2_staging_dir", settings.v2_staging_dir)),
        "v2_remote_host": st.session_state.get("custom_v2_remote_host", settings.v2_remote_host),
        "v2_remote_port": int(st.session_state.get("custom_v2_remote_port", settings.v2_remote_port)),
        "v2_remote_user": st.session_state.get("custom_v2_remote_user", settings.v2_remote_user),
        "v2_remote_ssh_key": st.session_state.get("custom_v2_remote_ssh_key", settings.v2_remote_ssh_key),
        "v2_remote_workspace_dir": st.session_state.get(
            "custom_v2_remote_workspace_dir", settings.v2_remote_workspace_dir
        ),
        "v2_runpod_pod_id": st.session_state.get("custom_v2_runpod_pod_id", settings.v2_runpod_pod_id),
        "v2_vast_instance_id": st.session_state.get("custom_v2_vast_instance_id", settings.v2_vast_instance_id),
        "v2_thunder_instance_id": st.session_state.get(
            "custom_v2_thunder_instance_id", settings.v2_thunder_instance_id
        ),
        "v2_colab_session": st.session_state.get("custom_v2_colab_session", settings.v2_colab_session),
        "v2_colab_gpu": st.session_state.get("custom_v2_colab_gpu", settings.v2_colab_gpu),
        "v2_auto_stop_instance": bool(
            st.session_state.get("custom_v2_auto_stop_instance", settings.v2_auto_stop_instance)
        ),
        "v2_commercial_license": bool(
            st.session_state.get("custom_v2_commercial_license", settings.v2_commercial_license)
        ),
    }


def _write_env_preserving_unmanaged(managed_kv: Dict[str, str], env_path: Path = Path(".env")) -> None:
    """기존 .env의 주석·빈 줄·사용자 커스텀 키를 보존하면서 관리 키만 안전하게 갱신합니다."""
    sanitized_kv = {
        k: str(v).replace("\r", " ").replace("\n", " ")
        for k, v in managed_kv.items()
    }
    out_lines: List[str] = []
    written_keys: set[str] = set()
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                out_lines.append(line)
                continue
            k = stripped.split("=", 1)[0].strip()
            if k in sanitized_kv:
                if k not in written_keys:
                    out_lines.append(f"{k}={sanitized_kv[k]}")
                    written_keys.add(k)
            else:
                out_lines.append(line)
    for k, v in sanitized_kv.items():
        if k not in written_keys:
            out_lines.append(f"{k}={v}")

    with open(env_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")


def apply_and_save_ai_config(cfg: Dict[str, Any], *, save_env: bool = True) -> None:
    """AI 설정을 전역 settings, session_state 및 .env 파일에 일괄 적용합니다."""
    settings.gemini_api_key = cfg["gemini_api_key"]
    settings.openrouter_api_key = cfg["openrouter_api_key"]
    settings.openrouter_base_url = cfg["openrouter_base_url"] or OPENROUTER_DEFAULT_BASE_URL
    settings.exaone_api_key = cfg["exaone_api_key"]
    settings.default_model = cfg["model"]
    settings.verifier_model = cfg["verifier_model"]
    settings.verifier_fallback_model = cfg["verifier_fallback_model"]
    settings.enable_ai_verification = bool(cfg["enable_ai_verification"])
    settings.stage2_model = cfg["stage2_model"]
    settings.visual_grounding_model = cfg["visual_grounding_model"]
    settings.enable_two_stage_grounding = bool(cfg["enable_two_stage_grounding"])
    settings.enable_crop_stage2 = bool(cfg.get("enable_crop_stage2", True))
    settings.vlm_media_resolution = cfg["media_resolution"]
    settings.vlm_thinking_level = cfg["thinking_level"]
    settings.reocr_mode = cfg["reocr_mode"]
    settings.reocr_model = cfg["reocr_model"]
    settings.exaone_reasoning_effort = cfg["exaone_effort"]
    settings.service_tier = cfg["service_tier"]
    settings.max_concurrent_workers = int(cfg["workers"])
    settings.padding_ratio = float(cfg["padding_ratio"])
    settings.max_retries = int(cfg["max_retries"])
    settings.price_input_per_1m = float(cfg["price_in"])
    settings.price_output_per_1m = float(cfg["price_out"])
    settings.auto_route_pdf_to_flash = bool(cfg["auto_route_pdf"])
    settings.pdf_routing_model = cfg["pdf_routing_model"]
    settings.pipeline_version = str(cfg.get("pipeline_version", settings.pipeline_version) or "v1")
    settings.v2_profile = str(cfg.get("v2_profile", settings.v2_profile) or "v2-100k")
    settings.v2_provider = str(cfg.get("v2_provider", settings.v2_provider) or "runpod")
    settings.v2_execution_mode = str(cfg.get("v2_execution_mode", settings.v2_execution_mode) or "on_pod")
    settings.v2_vllm_endpoints = str(cfg.get("v2_vllm_endpoints", settings.v2_vllm_endpoints))
    settings.v2_staging_dir = Path(str(cfg.get("v2_staging_dir", settings.v2_staging_dir)))
    settings.v2_remote_host = str(cfg.get("v2_remote_host", settings.v2_remote_host))
    settings.v2_remote_port = int(cfg.get("v2_remote_port", settings.v2_remote_port))
    settings.v2_remote_user = str(cfg.get("v2_remote_user", settings.v2_remote_user) or "root")
    settings.v2_remote_ssh_key = str(cfg.get("v2_remote_ssh_key", settings.v2_remote_ssh_key))
    settings.v2_remote_workspace_dir = str(
        cfg.get("v2_remote_workspace_dir", settings.v2_remote_workspace_dir) or "/workspace/gp-newspaper-ocr"
    )
    settings.v2_runpod_pod_id = str(cfg.get("v2_runpod_pod_id", settings.v2_runpod_pod_id))
    settings.v2_vast_instance_id = str(cfg.get("v2_vast_instance_id", settings.v2_vast_instance_id))
    settings.v2_thunder_instance_id = str(cfg.get("v2_thunder_instance_id", settings.v2_thunder_instance_id))
    settings.v2_colab_session = str(cfg.get("v2_colab_session", settings.v2_colab_session))
    settings.v2_colab_gpu = str(cfg.get("v2_colab_gpu", settings.v2_colab_gpu) or "L4")
    settings.v2_auto_stop_instance = bool(cfg.get("v2_auto_stop_instance", settings.v2_auto_stop_instance))
    settings.v2_commercial_license = bool(cfg.get("v2_commercial_license", settings.v2_commercial_license))

    st.session_state["custom_gemini_api_key"] = cfg["gemini_api_key"]
    st.session_state["custom_openrouter_api_key"] = cfg["openrouter_api_key"]
    st.session_state["custom_openrouter_base_url"] = settings.openrouter_base_url
    st.session_state["custom_exaone_api_key"] = cfg["exaone_api_key"]
    st.session_state["custom_model"] = cfg["model"]
    st.session_state["custom_verifier_model"] = cfg["verifier_model"]
    st.session_state["custom_verifier_fallback_model"] = cfg["verifier_fallback_model"]
    st.session_state["custom_enable_ai_verification"] = bool(cfg["enable_ai_verification"])
    st.session_state["custom_stage2_model"] = cfg["stage2_model"]
    st.session_state["custom_visual_grounding_model"] = cfg["visual_grounding_model"]
    st.session_state["custom_two_stage_grounding"] = bool(cfg["enable_two_stage_grounding"])
    st.session_state["custom_crop_stage2"] = bool(cfg.get("enable_crop_stage2", True))
    st.session_state["custom_media_resolution"] = cfg["media_resolution"]
    st.session_state["custom_thinking_level"] = cfg["thinking_level"]
    st.session_state["custom_reocr_mode"] = cfg["reocr_mode"]
    st.session_state["custom_reocr_model"] = cfg["reocr_model"]
    st.session_state["custom_exaone_effort"] = cfg["exaone_effort"]
    st.session_state["custom_service_tier"] = cfg["service_tier"]
    st.session_state["custom_workers"] = int(cfg["workers"])
    st.session_state["custom_auto_route_pdf"] = bool(cfg["auto_route_pdf"])
    st.session_state["custom_pdf_routing_model"] = cfg["pdf_routing_model"]
    st.session_state["custom_padding_ratio"] = float(cfg["padding_ratio"])
    st.session_state["custom_max_retries"] = int(cfg["max_retries"])
    st.session_state["custom_price_input_per_1m"] = float(cfg["price_in"])
    st.session_state["custom_price_output_per_1m"] = float(cfg["price_out"])
    st.session_state["custom_system_instruction"] = (cfg.get("custom_sys_prompt") or "").strip()
    st.session_state["custom_verifier_prompt"] = (cfg.get("custom_ver_prompt") or "").strip()
    st.session_state["custom_pipeline_version"] = settings.pipeline_version
    st.session_state["custom_v2_profile"] = settings.v2_profile
    st.session_state["custom_v2_provider"] = settings.v2_provider
    st.session_state["custom_v2_execution_mode"] = settings.v2_execution_mode
    st.session_state["custom_v2_vllm_endpoints"] = settings.v2_vllm_endpoints
    st.session_state["custom_v2_staging_dir"] = str(settings.v2_staging_dir)
    st.session_state["custom_v2_remote_host"] = settings.v2_remote_host
    st.session_state["custom_v2_remote_port"] = int(settings.v2_remote_port)
    st.session_state["custom_v2_remote_user"] = settings.v2_remote_user
    st.session_state["custom_v2_remote_ssh_key"] = settings.v2_remote_ssh_key
    st.session_state["custom_v2_remote_workspace_dir"] = settings.v2_remote_workspace_dir
    st.session_state["custom_v2_runpod_pod_id"] = settings.v2_runpod_pod_id
    st.session_state["custom_v2_vast_instance_id"] = settings.v2_vast_instance_id
    st.session_state["custom_v2_thunder_instance_id"] = settings.v2_thunder_instance_id
    st.session_state["custom_v2_colab_session"] = settings.v2_colab_session
    st.session_state["custom_v2_colab_gpu"] = settings.v2_colab_gpu
    st.session_state["custom_v2_auto_stop_instance"] = bool(settings.v2_auto_stop_instance)
    st.session_state["custom_v2_commercial_license"] = bool(settings.v2_commercial_license)

    if save_env:
        managed_kv = {
            "GEMINI_API_KEY": cfg["gemini_api_key"],
            "OPENROUTER_API_KEY": cfg["openrouter_api_key"],
            "OPENROUTER_BASE_URL": settings.openrouter_base_url,
            "DEFAULT_MODEL": cfg["model"],
            "STAGE2_MODEL": cfg["stage2_model"],
            "VISUAL_GROUNDING_MODEL": cfg["visual_grounding_model"],
            "ENABLE_TWO_STAGE_GROUNDING": str(bool(cfg["enable_two_stage_grounding"])).lower(),
            "ENABLE_CROP_STAGE2": str(bool(cfg.get("enable_crop_stage2", True))).lower(),
            "VERIFIER_MODEL": cfg["verifier_model"],
            "VERIFIER_FALLBACK_MODEL": cfg["verifier_fallback_model"],
            "EXAONE_API_KEY": cfg["exaone_api_key"],
            "EXAONE_BASE_URL": settings.exaone_base_url,
            "EXAONE_REASONING_EFFORT": cfg["exaone_effort"],
            "VLM_THINKING_LEVEL": cfg["thinking_level"],
            "VLM_MEDIA_RESOLUTION": cfg["media_resolution"],
            "SERVICE_TIER": cfg["service_tier"],
            "REOCR_MODE": cfg["reocr_mode"],
            "REOCR_MODEL": cfg["reocr_model"],
            "DATASET_INPUT_DIR": str(settings.dataset_input_dir),
            "DATASET_OUTPUT_DIR": str(settings.dataset_output_dir),
            "CHECKPOINT_DB_PATH": str(settings.checkpoint_db_path),
            "MAX_CONCURRENT_WORKERS": str(int(cfg["workers"])),
            "PADDING_RATIO": str(float(cfg["padding_ratio"])),
            "MAX_RETRIES": str(int(cfg["max_retries"])),
            "PDF_RENDER_DPI": str(settings.pdf_render_dpi),
            "VERIFIER_PAGE_TIMEOUT_SEC": str(settings.verifier_page_timeout_sec),
            "EXAONE_READ_TIMEOUT_SEC": str(settings.exaone_read_timeout_sec),
            "ENABLE_AI_VERIFICATION": str(bool(cfg["enable_ai_verification"])).lower(),
            "UI_IMMEDIATE_MAX_PAGES": str(settings.ui_immediate_max_pages),
            "PRICE_INPUT_PER_1M": str(float(cfg["price_in"])),
            "PRICE_OUTPUT_PER_1M": str(float(cfg["price_out"])),
            "MEDIA_CDN_BASE_URL": settings.media_cdn_base_url,
            "AUTO_ROUTE_PDF_TO_FLASH": str(bool(cfg["auto_route_pdf"])).lower(),
            "PDF_ROUTING_MODEL": cfg["pdf_routing_model"],
            "PIPELINE_VERSION": settings.pipeline_version,
            "V2_PROFILE": settings.v2_profile,
            "V2_PROVIDER": settings.v2_provider,
            "V2_EXECUTION_MODE": settings.v2_execution_mode,
            "V2_VLLM_ENDPOINTS": settings.v2_vllm_endpoints,
            "V2_STAGING_DIR": str(settings.v2_staging_dir),
            "V2_REMOTE_HOST": settings.v2_remote_host,
            "V2_REMOTE_PORT": str(int(settings.v2_remote_port)),
            "V2_REMOTE_USER": settings.v2_remote_user,
            "V2_REMOTE_SSH_KEY": settings.v2_remote_ssh_key,
            "V2_REMOTE_WORKSPACE_DIR": settings.v2_remote_workspace_dir,
            "RUNPOD_POD_ID": settings.v2_runpod_pod_id,
            "VAST_INSTANCE_ID": settings.v2_vast_instance_id,
            "THUNDER_INSTANCE_ID": settings.v2_thunder_instance_id,
            "COLAB_SESSION_NAME": settings.v2_colab_session,
            "COLAB_GPU_TYPE": settings.v2_colab_gpu,
            "V2_AUTO_STOP_INSTANCE": str(bool(settings.v2_auto_stop_instance)).lower(),
            "V2_COMMERCIAL_LICENSE": str(bool(settings.v2_commercial_license)).lower(),
        }
        _write_env_preserving_unmanaged(managed_kv)

    # 위젯 키를 초기화하여 다음 rerun 시 갱신된 custom_* 값으로 동기화
    for k in list(st.session_state.keys()):
        if str(k).startswith("ai_cfg_"):
            st.session_state.pop(k, None)
    for k in ("chk_v2_auto_stop", "chk_v2_external_managed", "chk_v2_mock_mode", "up_mock", "up_verify"):
        st.session_state.pop(k, None)
    st.session_state["_sync_sidebar_pipeline_version"] = settings.pipeline_version


def set_pipeline_version_and_save(version: str, *, save_env: bool = True) -> None:
    """파이프라인 엔진 버전('v1' 또는 'v2')을 전환하여 settings, session_state 및 .env에 반영합니다."""
    norm_version = str(version or "v1").strip().lower()
    if norm_version not in _PIPELINE_VERSION_OPTIONS:
        raise ValueError(f"Unsupported pipeline_version: {version!r}")

    settings.pipeline_version = norm_version
    st.session_state["custom_pipeline_version"] = norm_version
    if st.session_state.get("ai_cfg_pipeline_version") != norm_version:
        st.session_state["_sync_tab5_pipeline_version"] = norm_version
    if st.session_state.get("sidebar_pipeline_version") != norm_version:
        st.session_state["_sync_sidebar_pipeline_version"] = norm_version

    if save_env:
        _write_env_preserving_unmanaged({"PIPELINE_VERSION": norm_version})


def build_vision_engine(
    cfg: Dict[str, Any],
    *,
    force_mock: Optional[bool] = None,
) -> GeminiVisionEngine:
    """현재 AI 설정 딕셔너리로 GeminiVisionEngine 인스턴스를 생성합니다."""
    is_mock = (
        bool(force_mock)
        if force_mock is not None
        else not has_vlm_credentials(cfg["model"], cfg["gemini_api_key"], cfg["openrouter_api_key"])
    )
    target_model = "mock" if is_mock else cfg["model"]
    return GeminiVisionEngine(
        api_key="MOCK" if is_mock else cfg["gemini_api_key"],
        model_name=target_model,
        mock_mode=is_mock,
        thinking_level=cfg["thinking_level"],
        media_resolution=cfg["media_resolution"],
        two_stage_grounding=cfg["enable_two_stage_grounding"],
        crop_stage2=cfg.get("enable_crop_stage2", True),
        visual_grounding_model=cfg["visual_grounding_model"],
        stage2_model=cfg["stage2_model"],
        reocr_model=cfg["reocr_model"],
        service_tier=cfg["service_tier"],
        pdf_routing_model=cfg["pdf_routing_model"],
        auto_route_pdf_to_flash=cfg["auto_route_pdf"],
        openrouter_api_key="MOCK" if is_mock else cfg["openrouter_api_key"],
        openrouter_base_url=cfg["openrouter_base_url"],
    )


def build_text_verifier(
    cfg: Dict[str, Any],
    *,
    force_mock: Optional[bool] = None,
    model_override: Optional[str] = None,
) -> AITextVerifier:
    """현재 AI 설정 딕셔너리로 AITextVerifier 인스턴스를 생성합니다."""
    target_model = model_override or cfg["verifier_model"]
    is_mock = bool(force_mock) or str(target_model).lower().startswith("mock")
    return AITextVerifier(
        api_key="MOCK" if is_mock else cfg["gemini_api_key"],
        model_name="mock" if is_mock else target_model,
        mock_mode=is_mock,
        exaone_api_key=cfg["exaone_api_key"],
        exaone_base_url=settings.exaone_base_url,
        exaone_reasoning_effort=cfg["exaone_effort"],
        custom_system_prompt=(cfg.get("custom_ver_prompt") or "").strip() or None,
        openrouter_api_key="MOCK" if is_mock else cfg["openrouter_api_key"],
        openrouter_base_url=cfg["openrouter_base_url"],
    )


def _detect_vlm_provider(model_name: str) -> str:
    low = (model_name or "").strip().lower()
    if low.startswith("mock"):
        return "mock"
    if is_openrouter_model(low):
        return "openrouter"
    return "gemini"


def _apply_preset_and_rerun(cfg: Dict[str, Any], preset_updates: Dict[str, Any], message: str) -> None:
    new_cfg = dict(cfg)
    new_cfg.update(preset_updates)
    apply_and_save_ai_config(new_cfg, save_env=True)
    st.session_state["ai_settings_toast"] = message
    st.rerun()


_PIPELINE_VERSION_LABELS: Dict[str, str] = {
    "v1": "v1: 기존 클라우드 API + 로컬 보조 LLM",
    "v2": "v2: 원격 GPU 클러스터 2x H100 순차 배치",
}

_V2_PROFILE_LABELS: Dict[str, str] = {
    "v2-100k": "v2-100k (권장 · Qwen4-35B-A3B-FP8 DP=2 + PaddleOCR-VL-1.8 + EXAONE-4.5-33B BF16)",
    "v2-50k": "v2-50k (고속/경제형 · Qwen4-35B-A3B-FP8 DP=2 + PaddleOCR-VL-1.8 + EXAONE-4.5-33B-FP8)",
    "v2-commercial": "v2-commercial (상업용 허용 · Qwen4-35B-A3B-FP8 + HyperCLOVAX-SEED-Think-32B)",
    "v2-flash-next": "v2-flash-next (실험용 · 2x H100 · Qwen3.8-Flash-Next-FP8 TP=2 + 51GB host RAM)",
    "v2-24g": "v2-24g (단일 24GB 실험용 · RTX PRO 4000 / 4090 / L4 · Qwen3.5-9B + PaddleOCR-VL-1.8)",
    "v2-colab-auto": "v2-colab-auto (Google Colab GPU 자동 감지 → T4/L4/A100 최적 선택)",
    "v2-colab-t4": "v2-colab-t4 (Colab T4 16GB · FP16 전용 · Qwen3.5-4B + PaddleOCR-VL-1.8)",
    "v2-colab-l4": "v2-colab-l4 (Colab L4 24GB · Qwen3.5-9B + PaddleOCR-VL-1.8)",
    "v2-colab-a100-40g": "v2-colab-a100-40g (Colab A100 40GB · Qwen3.8-27B-FP8 + PaddleOCR-VL-1.8 + Qwen3.5-9B)",
    "v2-colab-a100-80g": "v2-colab-a100-80g (Colab A100 80GB · Qwen3.8-27B BF16 + PaddleOCR-VL-1.8 + EXAONE-4.5-33B BF16)",
}

_V2_PROVIDER_LABELS: Dict[str, str] = {
    "runpod": "Runpod (2x H100 Pod / runpodctl)",
    "vastai": "Vast.ai (2x H100 Instance / SSH + CLI)",
    "thunder": "Thunder Compute (tnr CLI + SSH)",
    "colab": "Google Colab (Google AI Pro 월 200 CCU · T4/L4/A100 단일 GPU)",
    "local": "Local (로컬 GPU / Mock 사전 검증)",
}

_V2_EXECUTION_MODE_LABELS: Dict[str, str] = {
    "on_pod": "on_pod — 원격 GPU Pod 내부에서 직접 순차 실행 (최고 속도 권장)",
    "remote_tunnel": "remote_tunnel — 로컬 PC에서 SSH 터널(18000/18001)로 원격 vLLM 제어",
}


def _render_v2_settings_body(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """v2 원격 GPU 클러스터(2x H100 순차 배치) 설정 UI를 렌더링하고 새 설정 딕셔너리를 반환합니다."""
    st.markdown("##### 🚀 v2 순차 배치 · 원격 GPU 클러스터 설정")
    st.caption(
        "Stage 1A(PP-DocLayoutV4 + Qwen4/Qwen3.8) → Stage 1B(SoM 기사 그룹핑) → "
        "Stage 2A(PaddleOCR-VL-1.8) → Stage 2B(Qwen4/Qwen3.8 정밀 전사) → Stage 3(EXAONE-4.5-33B / HyperCLOVAX) 순차 모델 로드·언로드 파이프라인입니다."
    )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("###### 1️⃣ v2 모델 프로파일 & 라이선스")
            prof_opts = list(V2_PROFILES)
            curr_prof = str(cfg.get("v2_profile", "v2-100k") or "v2-100k").strip()
            if curr_prof not in prof_opts:
                try:
                    from gp_newspaper_ocr.v2.config_v2 import get_v2_profile

                    curr_prof = get_v2_profile(curr_prof).name
                except (ValueError, RuntimeError):
                    curr_prof = prof_opts[0]
            if curr_prof not in prof_opts:
                curr_prof = prof_opts[0]
            v2_profile_choice = st.selectbox(
                "v2 모델 프로파일",
                options=prof_opts,
                index=prof_opts.index(curr_prof),
                format_func=lambda p: _V2_PROFILE_LABELS.get(p, p),
                key="ai_cfg_v2_profile",
            )
            v2_commercial_choice = st.checkbox(
                "상업적 라이선스 모드 (EXAONE → HyperCLOVAX-SEED-Think-32B 자동 전환)",
                value=bool(cfg.get("v2_commercial_license", False)),
                key="ai_cfg_v2_commercial",
            )
            v2_endpoints_input = st.text_input(
                "vLLM OpenAI 호환 엔드포인트 (쉼표 구분)",
                value=str(cfg.get("v2_vllm_endpoints", settings.v2_vllm_endpoints)),
                key="ai_cfg_v2_endpoints",
                help="DP=2 기본값: http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1 (remote_tunnel 시 18000/18001 사용)",
            )
            v2_staging_input = st.text_input(
                "v2 중간 산출물 스테이징 디렉토리",
                value=str(cfg.get("v2_staging_dir", settings.v2_staging_dir)),
                key="ai_cfg_v2_staging_dir",
            )

    with c2:
        with st.container(border=True):
            st.markdown("###### 2️⃣ 클라우드 GPU 공급자 & 실행 모드")
            prov_opts = list(V2_PROVIDERS)
            curr_prov = cfg.get("v2_provider", "runpod")
            if curr_prov not in prov_opts:
                curr_prov = prov_opts[0]
            v2_provider_choice = st.selectbox(
                "GPU 클라우드 공급자",
                options=prov_opts,
                index=prov_opts.index(curr_prov),
                format_func=lambda p: _V2_PROVIDER_LABELS.get(p, p),
                key="ai_cfg_v2_provider",
            )

            mode_opts = list(V2_EXECUTION_MODES)
            curr_mode = cfg.get("v2_execution_mode", "on_pod")
            if curr_mode not in mode_opts:
                curr_mode = mode_opts[0]
            v2_mode_choice = st.selectbox(
                "실행 모드 (Execution Mode)",
                options=mode_opts,
                index=mode_opts.index(curr_mode),
                format_func=lambda m: _V2_EXECUTION_MODE_LABELS.get(m, m),
                key="ai_cfg_v2_exec_mode",
            )
            v2_auto_stop_choice = st.checkbox(
                "배치 완료 후 원격 GPU 인스턴스 자동 중지 (Auto-Stop · 과금 방지)",
                value=bool(cfg.get("v2_auto_stop_instance", True)),
                key="ai_cfg_v2_auto_stop",
            )

    with st.container(border=True):
        st.markdown("###### 3️⃣ 원격 SSH 접속 · 인스턴스 식별자")
        s1, s2, s3 = st.columns(3)
        with s1:
            v2_host_input = st.text_input(
                "원격 SSH Host / IP",
                value=str(cfg.get("v2_remote_host", "")),
                key="ai_cfg_v2_remote_host",
                placeholder="예: 194.68.245.10 또는 ssh.runpod.io",
            )
            v2_port_input = st.number_input(
                "원격 SSH Port",
                min_value=1,
                max_value=65535,
                value=int(cfg.get("v2_remote_port", 22)),
                key="ai_cfg_v2_remote_port",
            )
        with s2:
            v2_user_input = st.text_input(
                "원격 SSH User",
                value=str(cfg.get("v2_remote_user", "root")),
                key="ai_cfg_v2_remote_user",
            )
            v2_ssh_key_input = st.text_input(
                "SSH 개인키 경로 (선택)",
                value=str(cfg.get("v2_remote_ssh_key", "")),
                key="ai_cfg_v2_remote_ssh_key",
                placeholder="예: ~/.ssh/id_ed25519",
            )
        with s3:
            v2_ws_dir_input = st.text_input(
                "원격 워크스페이스 디렉토리",
                value=str(cfg.get("v2_remote_workspace_dir", "/workspace/gp-newspaper-ocr")),
                key="ai_cfg_v2_remote_ws_dir",
            )
            v2_runpod_id_input = st.text_input(
                "Runpod Pod ID (RUNPOD_POD_ID)",
                value=str(cfg.get("v2_runpod_pod_id", "")),
                key="ai_cfg_v2_runpod_id",
            )

        id1, id2 = st.columns(2)
        with id1:
            v2_vast_id_input = st.text_input(
                "Vast.ai Instance ID (VAST_INSTANCE_ID)",
                value=str(cfg.get("v2_vast_instance_id", "")),
                key="ai_cfg_v2_vast_id",
            )
            v2_colab_session_input = st.text_input(
                "Google Colab CLI 세션 이름 (COLAB_SESSION_NAME)",
                value=str(cfg.get("v2_colab_session", "")),
                key="ai_cfg_v2_colab_session",
                placeholder="예: gp-ocr (google-colab-cli 원격 제어 시 입력)",
            )
        with id2:
            v2_thunder_id_input = st.text_input(
                "Thunder Compute Instance ID (THUNDER_INSTANCE_ID)",
                value=str(cfg.get("v2_thunder_instance_id", "")),
                key="ai_cfg_v2_thunder_id",
            )
            colab_gpu_opts = ["L4", "A100", "T4", "H100"]
            curr_cgpu = str(cfg.get("v2_colab_gpu", "L4") or "L4").strip().upper()
            if curr_cgpu not in colab_gpu_opts:
                colab_gpu_opts.insert(0, curr_cgpu)
            v2_colab_gpu_choice = st.selectbox(
                "Colab CLI 요청 GPU (COLAB_GPU_TYPE)",
                options=colab_gpu_opts,
                index=colab_gpu_opts.index(curr_cgpu),
                key="ai_cfg_v2_colab_gpu",
            )

    auto_flag = "--auto-stop" if v2_auto_stop_choice else "--no-auto-stop"
    comm_flag = " --commercial" if v2_commercial_choice else ""
    if v2_provider_choice == "colab" and v2_colab_session_input.strip():
        sess_arg = v2_colab_session_input.strip()
        st.code(
            f"newspaper-ocr colab-launch --session {sess_arg} --gpu {v2_colab_gpu_choice} "
            f"--profile {v2_profile_choice} --phase all --push --pull{comm_flag}",
            language="bash",
        )
    else:
        st.code(
            f"newspaper-ocr v2-sync push --provider {v2_provider_choice}\n"
            f"newspaper-ocr run-v2 --profile {v2_profile_choice} --provider {v2_provider_choice} --phase all {auto_flag}{comm_flag}\n"
            f"newspaper-ocr v2-sync pull --provider {v2_provider_choice}",
            language="bash",
        )

    new_cfg = dict(cfg)
    new_cfg.update(
        {
            "pipeline_version": "v2",
            "v2_profile": v2_profile_choice,
            "v2_provider": v2_provider_choice,
            "v2_execution_mode": v2_mode_choice,
            "v2_vllm_endpoints": v2_endpoints_input.strip(),
            "v2_staging_dir": v2_staging_input.strip() or "./output_dataset/.v2_staging",
            "v2_remote_host": v2_host_input.strip(),
            "v2_remote_port": int(v2_port_input),
            "v2_remote_user": v2_user_input.strip() or "root",
            "v2_remote_ssh_key": v2_ssh_key_input.strip(),
            "v2_remote_workspace_dir": v2_ws_dir_input.strip() or "/workspace/gp-newspaper-ocr",
            "v2_runpod_pod_id": v2_runpod_id_input.strip(),
            "v2_vast_instance_id": v2_vast_id_input.strip(),
            "v2_thunder_instance_id": v2_thunder_id_input.strip(),
            "v2_colab_session": v2_colab_session_input.strip(),
            "v2_colab_gpu": v2_colab_gpu_choice,
            "v2_auto_stop_instance": bool(v2_auto_stop_choice),
            "v2_commercial_license": bool(v2_commercial_choice),
        }
    )
    return new_cfg


def _render_v1_settings_body(
    cfg: Dict[str, Any],
    cached_local_status_fn: Callable[[str, str], tuple],
) -> Dict[str, Any]:
    """기존 v1 클라우드 API + 로컬 보조 LLM 설정 UI를 렌더링하고 새 설정 딕셔너리를 반환합니다."""
    # ------------------------------------------------------------------
    # 1. 원클릭 추천 프리셋 (hy4 기본 중심)
    # ------------------------------------------------------------------
    st.markdown("##### ⚡ 원클릭 추천 프리셋")
    pr1, pr2, pr3, pr4 = st.columns(4)
    with pr1:
        with st.container(border=True):
            st.markdown("**🏆 Gemini 4 Hydrogen 표준**")
            st.caption("Gemini 4 Hydrogen + Stage-2 Flash + 로컬 Gemma 4")
            if st.button("이 프리셋 적용", key="preset_hy4_gemini", type="primary", width="stretch"):
                _apply_preset_and_rerun(
                    cfg,
                    {
                        "model": DEFAULT_VLM_MODEL,
                        "stage2_model": DEFAULT_STAGE2_MODEL,
                        "visual_grounding_model": DEFAULT_VISUAL_GROUNDING_MODEL,
                        "reocr_model": DEFAULT_REOCR_MODEL,
                        "pdf_routing_model": DEFAULT_PDF_ROUTING_MODEL,
                        "verifier_model": DEFAULT_LOCAL_LLM_MODEL,
                        "thinking_level": "medium",
                        "media_resolution": "high",
                        "service_tier": "flex",
                        "reocr_mode": "adaptive",
                        "auto_route_pdf": True,
                        "enable_two_stage_grounding": True,
                        "enable_crop_stage2": True,
                        "enable_ai_verification": True,
                    },
                    "🏆 Gemini 4 Hydrogen 표준 모드(+ 로컬 Gemma 4)가 저장·적용되었습니다!",
                )

    with pr2:
        with st.container(border=True):
            st.markdown("**🟣 OpenRouter · Tencent Hy4**")
            st.caption("tencent/hy4 + hy4-flash (OpenRouter 통합 실행)")
            if st.button("이 프리셋 적용", key="preset_hy4_openrouter", width="stretch"):
                _apply_preset_and_rerun(
                    cfg,
                    {
                        "model": DEFAULT_OPENROUTER_VLM_MODEL,
                        "stage2_model": "openrouter/tencent/hy4-flash",
                        "visual_grounding_model": "openrouter/tencent/hy4-flash",
                        "reocr_model": "openrouter/tencent/hy4-flash",
                        "pdf_routing_model": "openrouter/tencent/hy4-flash",
                        "verifier_model": (
                            cfg["verifier_model"]
                            if is_local_model(cfg["verifier_model"])
                            else "openrouter/tencent/hy4-flash"
                        ),
                        "thinking_level": "medium",
                        "media_resolution": "high",
                        "reocr_mode": "adaptive",
                        "auto_route_pdf": True,
                        "enable_two_stage_grounding": True,
                        "enable_crop_stage2": True,
                        "enable_ai_verification": True,
                    },
                    "🟣 OpenRouter Tencent Hy4 모드가 저장·적용되었습니다! OpenRouter API 키를 확인해 주세요.",
                )

    with pr3:
        with st.container(border=True):
            st.markdown("**⚡ 고속 · 저비용 모드**")
            st.caption("3.8 Flash 중심 · PDF/근현대 지면 대량 고속 처리")
            if st.button("이 프리셋 적용", key="preset_fast_flash", width="stretch"):
                use_or = is_openrouter_model(cfg["model"])
                fast_m = "openrouter/google/gemini-3.8-flash" if use_or else "gemini-3.8-flash"
                _apply_preset_and_rerun(
                    cfg,
                    {
                        "model": fast_m,
                        "stage2_model": fast_m,
                        "visual_grounding_model": fast_m,
                        "reocr_model": fast_m,
                        "pdf_routing_model": fast_m,
                        "thinking_level": "low",
                        "media_resolution": "high",
                        "service_tier": "flex",
                        "reocr_mode": "defect_only",
                        "auto_route_pdf": True,
                        "enable_two_stage_grounding": True,
                        "enable_crop_stage2": True,
                    },
                    f"⚡ 고속·저비용 모드({fast_m})가 저장·적용되었습니다!",
                )

    with pr4:
        with st.container(border=True):
            st.markdown("**🧪 오프라인 Mock 테스트**")
            st.caption("API 과금 없이 UI·내보내기·검수 파이프라인 검증")
            if st.button("이 프리셋 적용", key="preset_mock", width="stretch"):
                _apply_preset_and_rerun(
                    cfg,
                    {
                        "model": "mock-simulation",
                        "verifier_model": "mock-simulation",
                    },
                    "🧪 Mock 시뮬레이션 모드가 저장·적용되었습니다!",
                )

    st.markdown("---")

    # ------------------------------------------------------------------
    # 2. 핵심 3단계 설정 (API 연결 · 1차 VLM · 2차 교열)
    # ------------------------------------------------------------------
    curr_provider = _detect_vlm_provider(cfg["model"])
    provider_options = ["gemini", "openrouter", "mock"]
    provider_labels = {
        "gemini": "🔵 Google Gemini 직접 연결 (Gemini 4 Hydrogen)",
        "openrouter": "🟣 OpenRouter 통합 API (Tencent Hy4 등)",
        "mock": "🧪 Mock 시뮬레이션",
    }

    with st.container(border=True):
        st.markdown("##### 1️⃣ API 연결 방식 & 인증 키")
        selected_provider = st.radio(
            "1차 비전(OCR) API 공급자 선택",
            options=provider_options,
            index=provider_options.index(curr_provider),
            format_func=lambda p: provider_labels[p],
            horizontal=True,
            key="ai_cfg_provider",
        )

        key_col1, key_col2 = st.columns(2)
        with key_col1:
            gemini_key_input = st.text_input(
                "Gemini API Key (Google AI Studio)",
                value=cfg["gemini_api_key"],
                type="password",
                key="ai_cfg_gemini_key",
                help="Google Gemini 직접 연결 시 필요합니다.",
            )
            if gemini_key_input.strip():
                st.caption("🟢 Gemini API 키 입력됨")
            elif selected_provider == "gemini":
                st.caption("⚠️ Gemini 직접 연결을 사용하려면 키를 입력하세요.")

        with key_col2:
            openrouter_key_input = st.text_input(
                "OpenRouter API Key (openrouter.ai/keys)",
                value=cfg["openrouter_api_key"],
                type="password",
                key="ai_cfg_openrouter_key",
                help="OpenRouter 통합 API(hy4, Claude, GPT, Qwen 등) 사용 시 필요합니다.",
            )
            or_b1, or_b2 = st.columns([2, 1])
            with or_b1:
                if openrouter_key_input.strip():
                    st.caption("🟣 OpenRouter API 키 입력됨")
                elif selected_provider == "openrouter":
                    st.caption("⚠️ OpenRouter 모델을 사용하려면 키를 입력하세요.")
            with or_b2:
                if st.button("🔌 연결 확인", key="btn_test_openrouter", width="stretch"):
                    ok, msg = check_openrouter_health(
                        openrouter_key_input,
                        base_url=st.session_state.get("ai_cfg_openrouter_base_url", cfg["openrouter_base_url"]),
                    )
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)

    col_vlm, col_ver = st.columns(2)

    # --- Step 2: 1차 비전/OCR 모델 ---
    with col_vlm:
        with st.container(border=True):
            st.markdown("##### 2️⃣ 1차 비전 / OCR 모델 (레이아웃 · 원문 추출)")
            if selected_provider == "mock":
                vlm_model_choice = "mock-simulation"
                st.info("🧪 현재 Mock 시뮬레이션 모드가 선택되었습니다.")
            elif selected_provider == "openrouter":
                or_vlm_opts = list(OPENROUTER_VLM_MODEL_OPTIONS)
                curr_vlm_val = cfg["model"] if is_openrouter_model(cfg["model"]) else DEFAULT_OPENROUTER_VLM_MODEL
                if curr_vlm_val not in or_vlm_opts:
                    or_vlm_opts.insert(0, curr_vlm_val)
                or_vlm_opts.append(_CUSTOM_OR_SENTINEL)
                vlm_idx = or_vlm_opts.index(curr_vlm_val)
                picked_or_vlm = st.selectbox(
                    "OpenRouter 1차 VLM 모델",
                    options=or_vlm_opts,
                    index=vlm_idx,
                    format_func=format_model_label,
                    key="ai_cfg_or_vlm_model",
                    help="Tencent Hy4(tencent/hy4) 또는 다른 멀티모달 모델을 선택하거나 직접 슬러그를 입력하세요.",
                )
                if picked_or_vlm == _CUSTOM_OR_SENTINEL:
                    custom_or_slug = st.text_input(
                        "OpenRouter 모델 슬러그 입력",
                        value=parse_openrouter_model_id(curr_vlm_val),
                        placeholder="예: tencent/hy4, tencent/hy4-flash, google/gemini-4-hydrogen",
                        key="ai_cfg_or_vlm_custom",
                    )
                    vlm_model_choice = normalize_openrouter_slug(custom_or_slug)
                else:
                    vlm_model_choice = picked_or_vlm
            else:
                gem_vlm_opts = [m for m in VLM_MODEL_OPTIONS if not m.startswith("mock")]
                curr_gem_val = cfg["model"] if (cfg["model"] in gem_vlm_opts) else DEFAULT_VLM_MODEL
                vlm_model_choice = st.selectbox(
                    "Google Gemini 1차 VLM 모델",
                    options=gem_vlm_opts,
                    index=gem_vlm_opts.index(curr_gem_val),
                    format_func=format_model_label,
                    key="ai_cfg_gem_vlm_model",
                    help="과거 신문 한자·세로쓰기에는 Gemini 4 Hydrogen을 권장합니다.",
                )

            q1, q2, q3 = st.columns(3)
            with q1:
                res_opts = list(VLM_MEDIA_RESOLUTIONS)
                res_idx = res_opts.index(cfg["media_resolution"]) if cfg["media_resolution"] in res_opts else res_opts.index("high")
                media_res_choice = st.selectbox(
                    "이미지 해상도",
                    options=res_opts,
                    index=res_idx,
                    key="ai_cfg_media_res",
                )
            with q2:
                think_opts = list(VLM_THINKING_LEVELS)
                think_idx = think_opts.index(cfg["thinking_level"]) if cfg["thinking_level"] in think_opts else think_opts.index("medium")
                thinking_choice = st.selectbox(
                    "추론 강도",
                    options=think_opts,
                    index=think_idx,
                    key="ai_cfg_thinking",
                    help="xhigh는 Gemini 4 Hydrogen 전용입니다.",
                )
            with q3:
                workers_choice = st.number_input(
                    "동시 워커 수",
                    min_value=1,
                    max_value=10,
                    value=int(cfg["workers"]),
                    key="ai_cfg_workers",
                )

    # --- Step 3: 2차 텍스트/캡션 교열 ---
    with col_ver:
        with st.container(border=True):
            st.markdown("##### 3️⃣ 2차 AI 텍스트 · 캡션 교열")
            enable_verify_choice = st.checkbox(
                "OCR 직후 AI 오독·오탈자 자동 교열 활성화",
                value=bool(cfg["enable_ai_verification"]),
                key="ai_cfg_enable_verify",
            )

            all_ver_opts: List[str] = list(VERIFIER_MODEL_OPTIONS)
            for orm in OPENROUTER_VERIFIER_MODEL_OPTIONS:
                if orm not in all_ver_opts:
                    all_ver_opts.append(orm)
            curr_ver_val = cfg["verifier_model"]
            if curr_ver_val not in all_ver_opts and curr_ver_val != _CUSTOM_OR_SENTINEL:
                all_ver_opts.insert(0, curr_ver_val)
            all_ver_opts.append(_CUSTOM_OR_SENTINEL)

            picked_ver = st.selectbox(
                "2차 교열 모델",
                options=all_ver_opts,
                index=all_ver_opts.index(curr_ver_val),
                format_func=format_model_label,
                key="ai_cfg_verifier_model",
                disabled=not enable_verify_choice,
            )
            if picked_ver == _CUSTOM_OR_SENTINEL:
                custom_ver_slug = st.text_input(
                    "OpenRouter 2차 교열 모델 슬러그",
                    value=parse_openrouter_model_id(curr_ver_val) if is_openrouter_model(curr_ver_val) else "google/gemini-3.8-flash",
                    key="ai_cfg_or_ver_custom",
                    disabled=not enable_verify_choice,
                )
                verifier_choice = normalize_openrouter_slug(custom_ver_slug)
            else:
                verifier_choice = picked_ver

            exaone_key_input = cfg["exaone_api_key"]
            exaone_effort_choice = cfg["exaone_effort"]
            fallback_model_choice = cfg["verifier_fallback_model"]

            if enable_verify_choice:
                if is_local_model(verifier_choice):
                    l_ok, l_present, _, l_summary = cached_local_status_fn(
                        verifier_choice, settings.local_llm_base_url
                    )
                    if l_ok and l_present:
                        st.caption(f"🟢 로컬 GPU 연결 양호 ({l_summary})")
                    else:
                        st.caption(f"⚠️ 로컬 GPU 미연결 ({l_summary}) — 장애 시 폴백 모델로 자동 전환됩니다.")
                    fb_candidates = [
                        "",
                        "k-exaone_v2.5",
                        "gemini-3.5-flash-lite",
                        "openrouter/tencent/hy4-flash",
                        "openrouter/tencent/hy4",
                        "openrouter/google/gemini-3.8-flash",
                        "openrouter/google/gemini-3.5-flash-lite",
                    ]
                    if fallback_model_choice not in fb_candidates:
                        fb_candidates.insert(1, fallback_model_choice)
                    fallback_model_choice = st.selectbox(
                        "로컬 GPU 장애 시 폴백 모델",
                        options=fb_candidates,
                        index=fb_candidates.index(fallback_model_choice),
                        format_func=lambda m: "(폴백 사용 안 함)" if not m else format_model_label(m),
                        key="ai_cfg_ver_fallback",
                    )
                elif is_exaone_model(verifier_choice):
                    ex1, ex2 = st.columns([2, 1])
                    with ex1:
                        exaone_key_input = st.text_input(
                            "K-EXAONE 2.5 API Key (무료 · docs.exaone.ai)",
                            value=cfg["exaone_api_key"],
                            type="password",
                            key="ai_cfg_exaone_key",
                        )
                    with ex2:
                        ex_eff_opts = list(EXAONE_REASONING_EFFORTS)
                        ex_idx = ex_eff_opts.index(cfg["exaone_effort"]) if cfg["exaone_effort"] in ex_eff_opts else 0
                        exaone_effort_choice = st.selectbox(
                            "EXAONE 추론 강도",
                            options=ex_eff_opts,
                            index=ex_idx,
                            key="ai_cfg_exaone_effort",
                            help="일괄 교열은 'low' 권장",
                        )
                elif is_openrouter_model(verifier_choice):
                    if openrouter_key_input.strip():
                        st.caption("🟣 상단 OpenRouter API 키로 2차 교열을 실행합니다.")
                    else:
                        st.caption("⚠️ 상단에서 OpenRouter API 키를 입력해 주세요.")

    # ------------------------------------------------------------------
    # 3. 고급 파이프라인 · 비용 · 커스텀 프롬프트 (접이식)
    # ------------------------------------------------------------------
    with st.expander("🔧 고급 파이프라인 · 1.5차 재독해 · 비용 · 커스텀 프롬프트 (필요 시에만 조정)", expanded=False):
        adv_c1, adv_c2, adv_c3 = st.columns(3)
        submodel_opts = list(
            dict.fromkeys(
                [
                    DEFAULT_STAGE2_MODEL,
                    DEFAULT_VLM_MODEL,
                    "gemini-4-argon",
                    "gemini-3.5-flash-lite",
                    "openrouter/tencent/hy4-flash",
                    "openrouter/tencent/hy4",
                    "openrouter/google/gemini-3.8-flash",
                    "openrouter/google/gemini-4-hydrogen",
                    "openrouter/google/gemini-3.5-flash-lite",
                    cfg["stage2_model"],
                    cfg["reocr_model"],
                    cfg["pdf_routing_model"],
                    cfg["visual_grounding_model"],
                ]
            )
        )

        with adv_c1:
            stage2_choice = st.selectbox(
                "Stage-2 원문 전사 모델",
                options=submodel_opts,
                index=submodel_opts.index(cfg["stage2_model"]),
                format_func=format_model_label,
                key="ai_cfg_stage2_model",
                help="1차 레이아웃 분석(Stage-1) 후 본문 전사를 담당할 모델입니다.",
            )
            reocr_opts = list(REOCR_MODES)
            reocr_idx = reocr_opts.index(cfg["reocr_mode"]) if cfg["reocr_mode"] in reocr_opts else 0
            reocr_choice = st.selectbox("1.5차 크롭 재독해 모드", options=reocr_opts, index=reocr_idx, key="ai_cfg_reocr_mode")

            reocr_m_opts = list(dict.fromkeys(list(REOCR_MODEL_OPTIONS) + [cfg["reocr_model"]]))
            reocr_model_choice = st.selectbox(
                "1.5차 재독해 모델",
                options=reocr_m_opts,
                index=reocr_m_opts.index(cfg["reocr_model"]),
                format_func=format_model_label,
                key="ai_cfg_reocr_model",
            )

        with adv_c2:
            two_stage_choice = st.checkbox(
                "2단계 네이티브 box_2d 그라운딩 사용",
                value=bool(cfg["enable_two_stage_grounding"]),
                key="ai_cfg_two_stage",
            )
            if not two_stage_choice:
                st.warning(
                    "⚠️ 2단계 그라운딩을 끄면 단일 패스로 좌표·본문을 동시에 생성하여 박스 이탈 및 텍스트 환각 위험이 높아집니다."
                )
            crop_stage2_choice = st.checkbox(
                "Stage-2 기사별 고배율 크롭 정밀 전사 (환각 방지 · 권장)",
                value=bool(cfg.get("enable_crop_stage2", True)),
                key="ai_cfg_crop_stage2",
                disabled=not two_stage_choice,
            )
            vg_choice = st.selectbox(
                "시각자산(Stage-1B) 그라운딩 모델",
                options=submodel_opts,
                index=submodel_opts.index(cfg["visual_grounding_model"]),
                format_func=format_model_label,
                key="ai_cfg_vg_model",
            )
            auto_route_pdf_choice = st.checkbox(
                "PDF 페이지 자동 Flash 라우팅",
                value=bool(cfg["auto_route_pdf"]),
                key="ai_cfg_auto_pdf",
            )
            pdf_route_choice = st.selectbox(
                "PDF 자동 라우팅 대상 모델",
                options=submodel_opts,
                index=submodel_opts.index(cfg["pdf_routing_model"]),
                format_func=format_model_label,
                key="ai_cfg_pdf_model",
            )

        with adv_c3:
            tier_opts = list(SERVICE_TIER_OPTIONS)
            tier_idx = tier_opts.index(cfg["service_tier"]) if cfg["service_tier"] in tier_opts else 0
            service_tier_choice = st.selectbox(
                "Gemini 서비스 티어",
                options=tier_opts,
                index=tier_idx,
                key="ai_cfg_service_tier",
                help="flex: 50% 할인 배치 최적 | standard: 표준 | priority: 우선 처리",
            )
            pad_ratio_choice = st.slider(
                "바운딩 박스 안전 여백 %",
                min_value=0.0,
                max_value=0.05,
                value=float(cfg["padding_ratio"]),
                step=0.005,
                key="ai_cfg_pad_ratio",
            )
            retries_choice = st.number_input(
                "최대 재시도 횟수",
                min_value=1,
                max_value=5,
                value=int(cfg["max_retries"]),
                key="ai_cfg_retries",
            )
            openrouter_base_url_input = st.text_input(
                "OpenRouter Base URL",
                value=cfg["openrouter_base_url"],
                key="ai_cfg_openrouter_base_url",
            )

        st.markdown("---")
        pr_in_c, pr_out_c = st.columns(2)
        with pr_in_c:
            price_in_val = st.number_input(
                "비용 추정 입력 단가 ($ / 1M tokens)",
                min_value=0.0,
                max_value=100.0,
                value=float(cfg["price_in"]),
                step=0.05,
                format="%.4f",
                key="ai_cfg_price_in",
            )
        with pr_out_c:
            price_out_val = st.number_input(
                "비용 추정 출력 단가 ($ / 1M tokens)",
                min_value=0.0,
                max_value=200.0,
                value=float(cfg["price_out"]),
                step=0.1,
                format="%.4f",
                key="ai_cfg_price_out",
            )

        pm_c1, pm_c2 = st.columns(2)
        with pm_c1:
            custom_sys_prompt_input = st.text_area(
                "커스텀 1차 VLM 시스템 프롬프트 (비우면 기본값)",
                value=cfg["custom_sys_prompt"],
                height=110,
                key="ai_cfg_custom_sys_prompt",
                placeholder="기본 SYSTEM_INSTRUCTION을 덮어쓸 지침이 있을 때만 입력하세요...",
            )
        with pm_c2:
            custom_ver_prompt_input = st.text_area(
                "커스텀 2차 AI 교열 프롬프트 (비우면 기본값)",
                value=cfg["custom_ver_prompt"],
                height=110,
                key="ai_cfg_custom_ver_prompt",
                placeholder="기본 VERIFIER_SYSTEM_PROMPT를 덮어쓸 지침이 있을 때만 입력하세요...",
            )

    # ------------------------------------------------------------------
    # 4. 저장 및 적용 버튼
    # ------------------------------------------------------------------
    if curr_provider != selected_provider:
        if selected_provider == "openrouter":
            if not is_openrouter_model(stage2_choice) and stage2_choice.lower().startswith("gemini-"):
                stage2_choice = f"openrouter/google/{stage2_choice}"
            if not is_openrouter_model(vg_choice) and vg_choice.lower().startswith("gemini-"):
                vg_choice = f"openrouter/google/{vg_choice}"
            if not is_openrouter_model(reocr_model_choice) and reocr_model_choice.lower().startswith("gemini-"):
                reocr_model_choice = f"openrouter/google/{reocr_model_choice}"
            if not is_openrouter_model(pdf_route_choice) and pdf_route_choice.lower().startswith("gemini-"):
                pdf_route_choice = f"openrouter/google/{pdf_route_choice}"
        elif selected_provider == "gemini":
            for _prefix in ("openrouter/google/",):
                if stage2_choice.lower().startswith(_prefix):
                    stage2_choice = stage2_choice[len(_prefix):]
                if vg_choice.lower().startswith(_prefix):
                    vg_choice = vg_choice[len(_prefix):]
                if reocr_model_choice.lower().startswith(_prefix):
                    reocr_model_choice = reocr_model_choice[len(_prefix):]
                if pdf_route_choice.lower().startswith(_prefix):
                    pdf_route_choice = pdf_route_choice[len(_prefix):]

    new_cfg: Dict[str, Any] = dict(cfg)
    new_cfg.update(
        {
            "pipeline_version": "v1",
            "gemini_api_key": gemini_key_input,
            "openrouter_api_key": openrouter_key_input,
            "openrouter_base_url": (openrouter_base_url_input or OPENROUTER_DEFAULT_BASE_URL).strip(),
            "exaone_api_key": exaone_key_input,
            "model": vlm_model_choice,
            "verifier_model": verifier_choice,
            "verifier_fallback_model": fallback_model_choice,
            "enable_ai_verification": bool(enable_verify_choice),
            "stage2_model": stage2_choice,
            "visual_grounding_model": vg_choice,
            "enable_two_stage_grounding": bool(two_stage_choice),
            "enable_crop_stage2": bool(crop_stage2_choice),
            "thinking_level": thinking_choice,
            "media_resolution": media_res_choice,
            "service_tier": service_tier_choice,
            "reocr_mode": reocr_choice,
            "reocr_model": reocr_model_choice,
            "exaone_effort": exaone_effort_choice,
            "auto_route_pdf": bool(auto_route_pdf_choice),
            "pdf_routing_model": pdf_route_choice,
            "workers": int(workers_choice),
            "padding_ratio": float(pad_ratio_choice),
            "max_retries": int(retries_choice),
            "price_in": float(price_in_val),
            "price_out": float(price_out_val),
            "custom_sys_prompt": custom_sys_prompt_input.strip(),
            "custom_ver_prompt": custom_ver_prompt_input.strip(),
        }
    )
    return new_cfg


def render_ai_settings_tab(
    cfg: Dict[str, Any],
    cached_local_status_fn: Callable[[str, str], tuple],
) -> None:
    """사용자가 쉽고 빠르게 AI 모델·API·고급 옵션을 설정할 수 있는 전용 메뉴 탭을 렌더링합니다."""
    st.markdown("#### ⚙️ AI 모델 · API 연결 · 파이프라인 설정")
    st.markdown(
        '<div class="workflow-nav-desc">'
        '복잡한 옵션을 펼치지 않고도 <strong>추천 프리셋</strong> 또는 <strong>핵심 3단계(연결 방식 · 1차 비전 · 2차 교열)</strong>만으로 '
        '<strong>Gemini 4 Hydrogen</strong>, <strong>OpenRouter (Tencent Hy4 등)</strong>, 로컬 GPU(Ollama) 및 '
        '<strong>v2 원격 2x H100 순차 클러스터</strong>를 설정할 수 있습니다.'
        '</div>',
        unsafe_allow_html=True,
    )

    if "ai_settings_toast" in st.session_state:
        st.success(st.session_state.pop("ai_settings_toast"))

    if "_sync_tab5_pipeline_version" in st.session_state:
        st.session_state.pop("_sync_tab5_pipeline_version", None)
        st.session_state.pop("ai_cfg_pipeline_version", None)

    curr_pipeline = str(cfg.get("pipeline_version", "v1"))
    if curr_pipeline not in _PIPELINE_VERSION_OPTIONS:
        curr_pipeline = "v1"

    with st.container(border=True):
        selected_pipeline = st.radio(
            "파이프라인 버전 선택",
            options=_PIPELINE_VERSION_OPTIONS,
            index=_PIPELINE_VERSION_OPTIONS.index(curr_pipeline),
            format_func=lambda p: _PIPELINE_VERSION_LABELS[p],
            horizontal=True,
            key="ai_cfg_pipeline_version",
        )

    if selected_pipeline == "v2":
        new_cfg = _render_v2_settings_body(cfg)
    else:
        new_cfg = _render_v1_settings_body(cfg, cached_local_status_fn)

    has_unsaved_changes = any(new_cfg.get(k) != cfg.get(k) for k in new_cfg)
    if has_unsaved_changes:
        st.info("💡 변경된 설정이 있습니다. 아래 **[💾 AI 설정 저장 및 적용]** 버튼을 눌러 저장해 주세요.")

    sv_c1, sv_c2 = st.columns([3, 1])
    with sv_c1:
        if st.button("💾 AI 설정 저장 및 적용 (.env 영구 반영)", type="primary", width="stretch", key="btn_save_ai_settings"):
            apply_and_save_ai_config(new_cfg, save_env=True)
            if selected_pipeline == "v2":
                st.session_state["ai_settings_toast"] = (
                    f"AI v2 클러스터 설정이 저장되었습니다! (프로파일: {new_cfg['v2_profile']}, 공급자: {new_cfg['v2_provider']})"
                )
            else:
                st.session_state["ai_settings_toast"] = (
                    f"AI 설정이 저장되었습니다! (1차: {format_model_label(new_cfg['model'])})"
                )
            st.rerun()
    with sv_c2:
        if st.button("↩️ 변경 취소", width="stretch", key="btn_reset_ai_settings_widgets", disabled=not has_unsaved_changes):
            for k in list(st.session_state.keys()):
                if str(k).startswith("ai_cfg_"):
                    st.session_state.pop(k, None)
            st.rerun()
