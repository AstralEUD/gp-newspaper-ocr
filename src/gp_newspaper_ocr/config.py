from __future__ import annotations

import os
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# 런처(newspaper-ocr serve)가 프로파일에 맞게 지정한 로컬 LLM 환경변수는 .env 덮어쓰기로부터 보호
_LAUNCHER_PROTECTED_ENV_KEYS = (
    "LOCAL_LLM_BASE_URL",
    "LOCAL_LLM_CONTEXT",
    "LOCAL_LLM_PARALLEL",
)


def _load_dotenv_preserving_launcher() -> None:
    saved = (
        {k: os.environ[k] for k in _LAUNCHER_PROTECTED_ENV_KEYS if k in os.environ}
        if os.environ.get("GP_LAUNCHER_MANAGED") == "1"
        else {}
    )
    load_dotenv(override=True)
    for k, v in saved.items():
        os.environ[k] = v


# .env 파일이 존재하는 경우 자동 로드 (시스템 환경변수 우선 덮어쓰기, 런처 지정값은 보존)
_load_dotenv_preserving_launcher()

# 2026-11-20 기준 지원 모델 및 옵션 상수 (UI / CLI / Engine 공통 참조)
LOCAL_MODEL_PREFIX = "ollama/"
OPENROUTER_MODEL_PREFIX = "openrouter/"
OPENROUTER_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_LOCAL_LLM_MODEL = "ollama/gemma4:12b-it-qat"

DEFAULT_VLM_MODEL = "gemini-4-hydrogen"
DEFAULT_OPENROUTER_VLM_MODEL = "openrouter/tencent/hy4"
DEFAULT_STAGE2_MODEL = "gemini-3.8-flash"
DEFAULT_PDF_ROUTING_MODEL = "gemini-3.8-flash"
DEFAULT_VERIFIER_MODEL = DEFAULT_LOCAL_LLM_MODEL
DEFAULT_VISUAL_GROUNDING_MODEL = "gemini-3.8-flash"
DEFAULT_REOCR_MODEL = "gemini-3.8-flash"

VLM_MODEL_OPTIONS = [
    "gemini-4-hydrogen",
    "gemini-4-argon",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "mock-simulation",
]

OPENROUTER_VLM_MODEL_OPTIONS = [
    "openrouter/tencent/hy4",
    "openrouter/tencent/hy4-flash",
    "openrouter/google/gemini-4-hydrogen",
    "openrouter/google/gemini-4-argon",
    "openrouter/google/gemini-3.8-flash",
    "openrouter/google/gemini-3.5-flash-lite",
    "openrouter/anthropic/claude-sonnet-4",
    "openrouter/openai/gpt-4.1",
    "openrouter/qwen/qwen2.5-vl-72b-instruct",
]

REOCR_MODEL_OPTIONS = [
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-4-argon",
    "gemini-4-neon",
    "gemini-4-carbon",
    "openrouter/tencent/hy4-flash",
    "openrouter/tencent/hy4",
    "openrouter/google/gemini-3.8-flash",
    "openrouter/google/gemini-4-hydrogen",
]

VERIFIER_MODEL_OPTIONS = [
    DEFAULT_LOCAL_LLM_MODEL,
    "k-exaone_v2.5",
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "mock-simulation",
]

OPENROUTER_VERIFIER_MODEL_OPTIONS = [
    "openrouter/tencent/hy4-flash",
    "openrouter/tencent/hy4",
    "openrouter/google/gemini-3.8-flash",
    "openrouter/google/gemini-3.5-flash-lite",
    "openrouter/google/gemini-4-hydrogen",
    "openrouter/anthropic/claude-sonnet-4",
    "openrouter/openai/gpt-4.1-mini",
    "openrouter/deepseek/deepseek-chat-v3-0324",
]

VLM_THINKING_LEVELS = ["off", "low", "medium", "high", "xhigh"]
VLM_MEDIA_RESOLUTIONS = ["low", "medium", "high", "ultra_high"]
REOCR_MODES = ["adaptive", "defect_only", "all", "off"]
EXAONE_REASONING_EFFORTS = ["low", "high", "max"]
SERVICE_TIER_OPTIONS = ["flex", "standard", "priority"]

V2_PROFILES = [
    "v2-100k",
    "v2-50k",
    "v2-flash-next",
    "v2-commercial",
    "v2-24g",
    "v2-colab-auto",
    "v2-colab-t4",
    "v2-colab-l4",
    "v2-colab-a100-40g",
    "v2-colab-a100-80g",
]
V2_PROVIDERS = ["runpod", "vastai", "thunder", "colab", "local"]
V2_EXECUTION_MODES = ["on_pod", "remote_tunnel"]
V2_PHASE_CHOICES = ["all", "1a", "1b", "2a", "2b", "3"]


def is_openrouter_model(model_name: Optional[str]) -> bool:
    """OpenRouter 통합 API를 사용하는 모델인지 판별합니다 ('openrouter/' 접두사 또는 'vendor/model' 형식)."""
    raw = (model_name or "").strip()
    if not raw:
        return False
    low = raw.lower()
    if low.startswith(OPENROUTER_MODEL_PREFIX):
        return True
    if low.startswith(LOCAL_MODEL_PREFIX) or low.startswith("models/") or low.startswith("mock"):
        return False
    return "/" in raw


def parse_openrouter_model_id(model_name: str) -> str:
    """'openrouter/' 접두사를 제거하고 OpenRouter API에 전달할 실제 모델 슬러그를 반환합니다."""
    raw = (model_name or "").strip()
    if raw.lower().startswith(OPENROUTER_MODEL_PREFIX):
        return raw[len(OPENROUTER_MODEL_PREFIX):].strip()
    return raw


def has_vlm_credentials(
    model_name: Optional[str],
    gemini_api_key: Optional[str],
    openrouter_api_key: Optional[str] = None,
) -> bool:
    """선택된 1차 VLM 모델에 필요한 API 키가 설정되어 있는지 반환합니다."""
    m = (model_name or "").strip().lower()
    if not m or m.startswith("mock"):
        return False
    if is_openrouter_model(m):
        return bool((openrouter_api_key or "").strip())
    return bool((gemini_api_key or "").strip())


class Settings(BaseModel):
    gemini_api_key: str = Field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "")
    )
    default_model: str = Field(
        default_factory=lambda: os.getenv("DEFAULT_MODEL", DEFAULT_VLM_MODEL)
    )
    verifier_model: str = Field(
        default_factory=lambda: os.getenv("VERIFIER_MODEL", DEFAULT_VERIFIER_MODEL)
    )
    exaone_api_key: str = Field(
        default_factory=lambda: os.getenv("EXAONE_API_KEY", "")
    )
    exaone_base_url: str = Field(
        default_factory=lambda: os.getenv("EXAONE_BASE_URL", "https://api.exaone.ai/v1")
    )
    exaone_reasoning_effort: str = Field(
        default_factory=lambda: os.getenv("EXAONE_REASONING_EFFORT", "low")
    )
    # OpenRouter 통합 API 설정 (모델명 'openrouter/...' 또는 'vendor/model' 사용 시 활성)
    openrouter_api_key: str = Field(
        default_factory=lambda: os.getenv("OPENROUTER_API_KEY", "")
    )
    openrouter_base_url: str = Field(
        default_factory=lambda: os.getenv("OPENROUTER_BASE_URL", OPENROUTER_DEFAULT_BASE_URL)
    )
    openrouter_site_url: str = Field(
        default_factory=lambda: os.getenv("OPENROUTER_SITE_URL", "")
    )
    openrouter_app_name: str = Field(
        default_factory=lambda: os.getenv("OPENROUTER_APP_NAME", "gp-newspaper-ocr")
    )
    # 로컬 GPU(Ollama) 2차 교열 설정 (모델명 접두사 'ollama/' 사용 시 활성)
    local_llm_base_url: str = Field(
        default_factory=lambda: os.getenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:11500/v1")
    )
    local_llm_context: int = Field(
        default_factory=lambda: int(os.getenv("LOCAL_LLM_CONTEXT", "12288"))
    )
    local_llm_parallel: int = Field(
        default_factory=lambda: max(1, int(os.getenv("LOCAL_LLM_PARALLEL", "2")))
    )
    local_llm_keep_alive: str = Field(
        default_factory=lambda: os.getenv("LOCAL_LLM_KEEP_ALIVE", "-1")
    )
    local_llm_breaker_threshold: int = Field(
        default_factory=lambda: max(1, int(os.getenv("LOCAL_LLM_BREAKER_THRESHOLD", "3")))
    )
    # 로컬 LLM 장애 시 사용할 폴백 교열 모델 (비우면 폴백 없이 명확한 오류)
    verifier_fallback_model: str = Field(
        default_factory=lambda: os.getenv("VERIFIER_FALLBACK_MODEL", "k-exaone_v2.5")
    )
    # Stage-2 원문 전사 전용 모델 (Stage-1은 default_model[Hydrogen], Stage-2는 빠르고 경제적인 Flash 기본)
    stage2_model: str = Field(
        default_factory=lambda: os.getenv("STAGE2_MODEL", DEFAULT_STAGE2_MODEL)
    )
    # PDF 기반 페이지 이미지 인식 시 자동 Flash 라우팅 설정
    auto_route_pdf_to_flash: bool = Field(
        default_factory=lambda: os.getenv("AUTO_ROUTE_PDF_TO_FLASH", "true").lower() in {"1", "true", "yes"}
    )
    pdf_routing_model: str = Field(
        default_factory=lambda: os.getenv("PDF_ROUTING_MODEL", DEFAULT_PDF_ROUTING_MODEL)
    )
    vlm_thinking_level: str = Field(
        default_factory=lambda: os.getenv("VLM_THINKING_LEVEL", "medium")
    )
    vlm_media_resolution: str = Field(
        default_factory=lambda: os.getenv("VLM_MEDIA_RESOLUTION", "high")
    )
    service_tier: str = Field(
        default_factory=lambda: os.getenv("SERVICE_TIER", "flex")
    )
    reocr_mode: str = Field(
        default_factory=lambda: os.getenv("REOCR_MODE", "adaptive")
    )
    reocr_model: str = Field(
        default_factory=lambda: os.getenv("REOCR_MODEL", DEFAULT_REOCR_MODEL)
    )
    dataset_input_dir: Path = Field(
        default_factory=lambda: Path(os.getenv("DATASET_INPUT_DIR", "./data/input"))
    )
    dataset_output_dir: Path = Field(
        default_factory=lambda: Path(os.getenv("DATASET_OUTPUT_DIR", "./output_dataset"))
    )
    checkpoint_db_path: Path = Field(
        default_factory=lambda: Path(
            os.getenv("CHECKPOINT_DB_PATH", "./output_dataset/run_state.sqlite")
        )
    )
    max_concurrent_workers: int = Field(
        default_factory=lambda: int(os.getenv("MAX_CONCURRENT_WORKERS", "4"))
    )
    padding_ratio: float = Field(
        default_factory=lambda: float(os.getenv("PADDING_RATIO", "0.01"))
    )
    max_retries: int = Field(
        default_factory=lambda: int(os.getenv("MAX_RETRIES", "3"))
    )
    # PDF 렌더링 해상도 (DPI). 216 DPI = pypdfium2 scale 3.0
    pdf_render_dpi: int = Field(
        default_factory=lambda: int(os.getenv("PDF_RENDER_DPI", "216"))
    )
    # 2단계 정밀 레이아웃/시각자산 그라운딩 설정
    visual_grounding_model: str = Field(
        default_factory=lambda: os.getenv("VISUAL_GROUNDING_MODEL", DEFAULT_VISUAL_GROUNDING_MODEL)
    )
    enable_two_stage_grounding: bool = Field(
        default_factory=lambda: os.getenv("ENABLE_TWO_STAGE_GROUNDING", "true").lower() in {"1", "true", "yes"}
    )
    enable_crop_stage2: bool = Field(
        default_factory=lambda: os.getenv("ENABLE_CROP_STAGE2", "true").lower() in {"1", "true", "yes"}
    )
    # 2차 AI 교열 지면당 최대 대기 시간(초) 및 EXAONE 단일 요청 읽기 타임아웃(초)
    verifier_page_timeout_sec: float = Field(
        default_factory=lambda: float(os.getenv("VERIFIER_PAGE_TIMEOUT_SEC", "360"))
    )
    exaone_read_timeout_sec: float = Field(
        default_factory=lambda: float(os.getenv("EXAONE_READ_TIMEOUT_SEC", "90"))
    )
    # OCR 직후 AI 교열 자동 적용 여부
    enable_ai_verification: bool = Field(
        default_factory=lambda: os.getenv("ENABLE_AI_VERIFICATION", "true").lower() in {"1", "true", "yes"}
    )
    # 웹 UI '즉시 분석' 최대 지면 수 (초과 시 배치 큐 사용 안내)
    ui_immediate_max_pages: int = Field(
        default_factory=lambda: int(os.getenv("UI_IMMEDIATE_MAX_PAGES", "20"))
    )
    # 비용 추정용 단가 (USD / 1M tokens). 0이면 토큰 수만 표시
    price_input_per_1m: float = Field(
        default_factory=lambda: float(os.getenv("PRICE_INPUT_PER_1M", "0"))
    )
    price_output_per_1m: float = Field(
        default_factory=lambda: float(os.getenv("PRICE_OUTPUT_PER_1M", "0"))
    )
    # CMS 웹 뉴스 발행용 미디어 베이스 URL (예: "/media", "https://cdn.myuniv.ac.kr")
    media_cdn_base_url: str = Field(
        default_factory=lambda: os.getenv("MEDIA_CDN_BASE_URL", "/media")
    )
    # 디버그 오버레이 저장 해상도 상한 및 JPEG 품질 (대용량 배치 디스크 절감)
    overlay_max_dimension: int = Field(
        default_factory=lambda: int(os.getenv("OVERLAY_MAX_DIMENSION", "2200"))
    )
    overlay_jpeg_quality: int = Field(
        default_factory=lambda: int(os.getenv("OVERLAY_JPEG_QUALITY", "82"))
    )
    # 토큰 절감 최적화 설정
    skip_stage2_on_clean_digital_pdf: bool = Field(
        default_factory=lambda: os.getenv("SKIP_STAGE2_ON_CLEAN_DIGITAL_PDF", "true").lower() in {"1", "true", "yes"}
    )
    flash_routing_min_year: int = Field(
        default_factory=lambda: int(os.getenv("FLASH_ROUTING_MIN_YEAR", "1990"))
    )
    enable_gemini_context_cache: bool = Field(
        default_factory=lambda: os.getenv("ENABLE_GEMINI_CONTEXT_CACHE", "false").lower() in {"1", "true", "yes"}
    )
    skip_merged_pdf_when_pages_exist: bool = Field(
        default_factory=lambda: os.getenv("SKIP_MERGED_PDF_WHEN_PAGES_EXIST", "true").lower() in {"1", "true", "yes"}
    )
    enable_vlm_result_cache: bool = Field(
        default_factory=lambda: os.getenv("ENABLE_VLM_RESULT_CACHE", "true").lower() in {"1", "true", "yes"}
    )
    max_tokens_per_page: int = Field(
        default_factory=lambda: int(os.getenv("MAX_TOKENS_PER_PAGE", "80000"))
    )
    # v2 원격 GPU 클러스터(2x H100) 순차 배치 파이프라인 설정 (기본값 v1 유지)
    pipeline_version: str = Field(
        default_factory=lambda: os.getenv("PIPELINE_VERSION", "v1")
    )
    v2_profile: str = Field(
        default_factory=lambda: os.getenv("V2_PROFILE", "v2-100k")
    )
    v2_provider: str = Field(
        default_factory=lambda: os.getenv("V2_PROVIDER", "runpod")
    )
    v2_execution_mode: str = Field(
        default_factory=lambda: os.getenv("V2_EXECUTION_MODE", "on_pod")
    )
    v2_vllm_endpoints: str = Field(
        default_factory=lambda: os.getenv(
            "V2_VLLM_ENDPOINTS",
            "http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1",
        )
    )
    v2_staging_dir: Path = Field(
        default_factory=lambda: Path(os.getenv("V2_STAGING_DIR", "./output_dataset/.v2_staging"))
    )
    v2_remote_host: str = Field(
        default_factory=lambda: os.getenv("V2_REMOTE_HOST", "")
    )
    v2_remote_port: int = Field(
        default_factory=lambda: int(os.getenv("V2_REMOTE_PORT", "22"))
    )
    v2_remote_user: str = Field(
        default_factory=lambda: os.getenv("V2_REMOTE_USER", "root")
    )
    v2_remote_ssh_key: str = Field(
        default_factory=lambda: os.getenv("V2_REMOTE_SSH_KEY", "")
    )
    v2_remote_workspace_dir: str = Field(
        default_factory=lambda: os.getenv("V2_REMOTE_WORKSPACE_DIR", "/workspace/gp-newspaper-ocr")
    )
    v2_runpod_pod_id: str = Field(
        default_factory=lambda: os.getenv("RUNPOD_POD_ID", "")
    )
    v2_vast_instance_id: str = Field(
        default_factory=lambda: os.getenv("VAST_INSTANCE_ID", "")
    )
    v2_thunder_instance_id: str = Field(
        default_factory=lambda: os.getenv("THUNDER_INSTANCE_ID", "")
    )
    v2_colab_session: str = Field(
        default_factory=lambda: os.getenv("COLAB_SESSION_NAME", "")
    )
    v2_colab_gpu: str = Field(
        default_factory=lambda: os.getenv("COLAB_GPU_TYPE", "L4")
    )
    v2_auto_stop_instance: bool = Field(
        default_factory=lambda: os.getenv("V2_AUTO_STOP_INSTANCE", "true").lower() in {"1", "true", "yes"}
    )
    v2_commercial_license: bool = Field(
        default_factory=lambda: os.getenv("V2_COMMERCIAL_LICENSE", "false").lower() in {"1", "true", "yes"}
    )

    def ensure_directories(self) -> None:
        """필요한 데이터 디렉토리를 생성합니다."""
        self.dataset_input_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_db_path.parent.mkdir(parents=True, exist_ok=True)


# 전역 기본 설정 인스턴스
settings = Settings()
