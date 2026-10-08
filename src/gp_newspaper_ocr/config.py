from __future__ import annotations

import os
from pathlib import Path
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# .env 파일이 존재하는 경우 자동 로드 (시스템 환경변수 우선 덮어쓰기)
load_dotenv(override=True)


class Settings(BaseModel):
    gemini_api_key: str = Field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "")
    )
    default_model: str = Field(
        default_factory=lambda: os.getenv("DEFAULT_MODEL", "gemini-3.8-flash")
    )
    verifier_model: str = Field(
        default_factory=lambda: os.getenv("VERIFIER_MODEL", "gemini-3.5-flash-lite")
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
        default_factory=lambda: int(os.getenv("MAX_CONCURRENT_WORKERS", "5"))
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

    def ensure_directories(self) -> None:
        """필요한 데이터 디렉토리를 생성합니다."""
        self.dataset_input_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_db_path.parent.mkdir(parents=True, exist_ok=True)


# 전역 기본 설정 인스턴스
settings = Settings()
