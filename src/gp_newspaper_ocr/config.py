from __future__ import annotations

import os
from pathlib import Path
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# .env 파일이 존재하는 경우 자동 로드
load_dotenv()


class Settings(BaseModel):
    gemini_api_key: str = Field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "")
    )
    default_model: str = Field(
        default_factory=lambda: os.getenv("DEFAULT_MODEL", "gemini-3.8-flash")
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

    def ensure_directories(self) -> None:
        """필요한 데이터 디렉토리를 생성합니다."""
        self.dataset_input_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_db_path.parent.mkdir(parents=True, exist_ok=True)


# 전역 기본 설정 인스턴스
settings = Settings()
