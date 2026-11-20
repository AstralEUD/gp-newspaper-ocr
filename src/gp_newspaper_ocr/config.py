from __future__ import annotations

import os
from pathlib import Path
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
DEFAULT_LOCAL_LLM_MODEL = "ollama/gemma4:12b-it-qat"

DEFAULT_VLM_MODEL = "gemini-4-hydrogen"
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

REOCR_MODEL_OPTIONS = [
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-4-argon",
    "gemini-4-neon",
    "gemini-4-carbon",
]

VERIFIER_MODEL_OPTIONS = [
    DEFAULT_LOCAL_LLM_MODEL,
    "k-exaone_v2.5",
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "mock-simulation",
]

VLM_THINKING_LEVELS = ["off", "low", "medium", "high", "xhigh"]
VLM_MEDIA_RESOLUTIONS = ["low", "medium", "high", "ultra_high"]
REOCR_MODES = ["adaptive", "defect_only", "all", "off"]
EXAONE_REASONING_EFFORTS = ["low", "high", "max"]
SERVICE_TIER_OPTIONS = ["flex", "standard", "priority"]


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
    # 로컬 GPU(DocLayout-YOLO ONNX) 사전 레이아웃 검출 힌트 및 캡션 경계 보정 (실험적 선택 기능 — 기본 OFF)
    enable_local_layout_hint: bool = Field(
        default_factory=lambda: os.getenv("ENABLE_LOCAL_LAYOUT_HINT", "false").lower() in {"1", "true", "yes"}
    )
    local_layout_conf: float = Field(
        default_factory=lambda: float(os.getenv("LOCAL_LAYOUT_CONF", "0.30"))
    )
    local_layout_model_path: str = Field(
        default_factory=lambda: os.getenv("LOCAL_LAYOUT_MODEL_PATH", "")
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

    def ensure_directories(self) -> None:
        """필요한 데이터 디렉토리를 생성합니다."""
        self.dataset_input_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_db_path.parent.mkdir(parents=True, exist_ok=True)


# 전역 기본 설정 인스턴스
settings = Settings()
