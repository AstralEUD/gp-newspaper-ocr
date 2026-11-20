"""로컬 GPU LLM(Ollama 호환 서버) 공통 유틸.

모델명 접두사 ``ollama/`` 를 사용하면 2차 AI 교열이 로컬 OpenAI 호환 서버로 전송됩니다.
(예: ``ollama/gemma4:12b-it-qat``)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlparse

import httpx

from gp_newspaper_ocr.config import LOCAL_MODEL_PREFIX, settings


class LocalLLMUnavailableError(RuntimeError):
    """로컬 LLM 서버에 연결할 수 없을 때 발생하는 오류(폴백/서킷브레이커 대상)."""


def is_local_model(model_name: Optional[str]) -> bool:
    """모델명이 로컬 LLM 접두사(``ollama/``)로 시작하는지 판별합니다."""
    return (model_name or "").strip().lower().startswith(LOCAL_MODEL_PREFIX)


def parse_local_model_id(model_name: str) -> str:
    """``ollama/gemma4:12b-it-qat`` -> ``gemma4:12b-it-qat`` (태그 보존)."""
    raw = (model_name or "").strip()
    if raw.lower().startswith(LOCAL_MODEL_PREFIX):
        raw = raw[len(LOCAL_MODEL_PREFIX):]
    return raw.strip()


def is_local_connection_error(exc: BaseException) -> bool:
    """서버 미기동/연결 거부 계열 오류만 장애로 간주합니다(느린 생성의 읽기 타임아웃은 제외)."""
    return isinstance(exc, (LocalLLMUnavailableError, httpx.ConnectError, httpx.ConnectTimeout))


def _server_root(base_url: str) -> str:
    """``http://127.0.0.1:11500/v1`` -> ``http://127.0.0.1:11500``"""
    parsed = urlparse(base_url)
    scheme = parsed.scheme or "http"
    netloc = parsed.netloc or parsed.path.split("/")[0]
    return f"{scheme}://{netloc}"


@dataclass
class LocalLLMHealth:
    ok: bool
    model_present: bool = False
    loaded_context: Optional[int] = None
    error: Optional[str] = None

    @property
    def summary(self) -> str:
        if not self.ok:
            return f"연결 실패: {self.error}"
        if not self.model_present:
            return "서버는 응답하지만 모델이 설치되어 있지 않습니다"
        ctx = f", 로딩 컨텍스트 {self.loaded_context}" if self.loaded_context else ""
        return f"정상{ctx}"


def check_local_llm_health(
    model_name: str,
    base_url: Optional[str] = None,
    timeout: float = 5.0,
    transport: Optional[httpx.BaseTransport] = None,
) -> LocalLLMHealth:
    """``/api/tags`` 로 서버·모델 존재를, ``/api/ps`` 로 적재된 컨텍스트 길이를 확인합니다."""
    root = _server_root(base_url or settings.local_llm_base_url)
    model_id = parse_local_model_id(model_name)
    try:
        with httpx.Client(timeout=timeout, transport=transport) as client:
            tags = client.get(f"{root}/api/tags")
            tags.raise_for_status()
            names = {str(m.get("name", "")) for m in tags.json().get("models", [])}
            wanted = {model_id, model_id if ":" in model_id else f"{model_id}:latest"}
            present = bool(names & wanted)

            loaded_ctx: Optional[int] = None
            try:
                ps = client.get(f"{root}/api/ps")
                if ps.status_code == 200:
                    for m in ps.json().get("models", []):
                        if str(m.get("name", "")) in wanted:
                            ctx = m.get("context_length")
                            loaded_ctx = int(ctx) if ctx else None
            except Exception:
                loaded_ctx = None
            return LocalLLMHealth(ok=True, model_present=present, loaded_context=loaded_ctx)
    except Exception as exc:  # noqa: BLE001 - 헬스체크는 모든 실패를 상태값으로 변환
        return LocalLLMHealth(ok=False, error=f"{type(exc).__name__}: {exc}"[:200])
