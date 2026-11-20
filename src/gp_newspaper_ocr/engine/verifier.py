from __future__ import annotations

import asyncio
import difflib
import json
import logging
import random
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, PrivateAttr

from gp_newspaper_ocr.config import (
    OPENROUTER_DEFAULT_BASE_URL,
    is_openrouter_model,
    parse_openrouter_model_id,
    settings,
)
from gp_newspaper_ocr.engine.local_llm import (
    LocalLLMUnavailableError,
    is_local_model,
    parse_local_model_id,
)
from gp_newspaper_ocr.engine.openrouter import (
    build_openrouter_headers,
    get_openrouter_provider_routing,
)
from gp_newspaper_ocr.extractor.hanja_utils import normalize_ocr_text
from gp_newspaper_ocr.models.schemas import Article, PageLayoutResult

logger = logging.getLogger(__name__)


def is_exaone_model(model_name: Optional[str]) -> bool:
    """OpenAI 호환 chat/completions 경로(K-EXAONE 클라우드 또는 로컬 ``ollama/`` 모델)를 쓰는 모델인지 판별합니다."""
    return "exaone" in (model_name or "").lower() or is_local_model(model_name)


def normalize_exaone_effort(effort: Optional[str]) -> str:
    """
    K-EXAONE 2.5 reasoning_effort 값을 API 허용 값('low', 'high', 'max')으로 정규화합니다.
    주의: 'medium', 'none', 'false' 등을 전송하면 K-EXAONE API가 400 오류를 반환합니다.
    """
    val = (effort or "low").strip().lower()
    if val in {"low", "high", "max"}:
        return val
    return "low"


def _parse_exaone_model_and_effort(model_name: str, default_effort: Optional[str]) -> Tuple[str, str]:
    """'k-exaone_v2.5:low' 같은 접미사 표기도 모델 ID와 effort로 안전하게 분리합니다."""
    raw = (model_name or "k-exaone_v2.5").strip()
    if ":" in raw:
        base, suffix = raw.rsplit(":", 1)
        if suffix.strip().lower() in {"low", "high", "max"}:
            return base.strip(), normalize_exaone_effort(suffix)
        return base.strip(), normalize_exaone_effort(default_effort)
    return raw, normalize_exaone_effort(default_effort)


class OCRCorrectionItem(BaseModel):
    """개별 오탈자/오독 교정 내역"""

    original_snippet: str = Field(description="오류가 있던 원문 텍스트 단편")
    corrected_snippet: str = Field(description="교정된 텍스트 단편")
    reason: str = Field(description="교정 사유 (예: '잉크 번짐으로 인한 대학->대합 오타 교정')")
    severity: str = Field(default="ocr_glyph_error", description="typo | ocr_glyph_error | formatting | severe")


class ArticleVerificationReport(BaseModel):
    """단일 기사에 대한 AI 텍스트 검증 및 교열 결과"""

    article_id: str
    original_headline: str
    verified_headline: str
    original_subtitle: Optional[str] = None
    verified_subtitle: Optional[str] = None
    original_body_text: str
    verified_body_text: str
    has_corrections: bool
    corrections_count: int = 0
    corrections: List[OCRCorrectionItem] = Field(default_factory=list)
    confidence_score: float = Field(default=1.0, ge=0.0, le=1.0, description="텍스트 신뢰도 점수 (0.0~1.0)")
    needs_reinspection: bool = Field(default=False, description="텍스트 훼손이 심해 재점검이 필요한지 여부")
    hard_block: bool = Field(default=False, description="숫자 변조/본문 급감·과도확장 등 원문 롤백 필수 여부")
    reinspection_reason: Optional[str] = None
    review_notes: str = ""
    _usage: dict = PrivateAttr(default_factory=dict)

    def __init__(self, **data: Any):
        u = data.pop("usage", None)
        super().__init__(**data)
        if u is not None:
            self._usage = u

    @property
    def usage(self) -> dict:
        return self._usage

    @usage.setter
    def usage(self, value: dict) -> None:
        self._usage = value


class PageVerificationSummary(BaseModel):
    """한 지면 전체 기사의 AI 검증 종합 요약"""

    page_id: str
    total_articles: int
    corrected_articles_count: int
    total_corrections: int
    articles_reports: List[ArticleVerificationReport]
    _total_usage: dict = PrivateAttr(default_factory=dict)
    _captions_applied: bool = PrivateAttr(default=False)

    def __init__(self, **data: Any):
        u = data.pop("total_usage", None)
        ca = data.pop("captions_applied", False)
        super().__init__(**data)
        if u is not None:
            self._total_usage = u
        self._captions_applied = bool(ca)

    @property
    def total_usage(self) -> dict:
        return self._total_usage

    @total_usage.setter
    def total_usage(self, value: dict) -> None:
        self._total_usage = value


class PatchOCRCorrectionItem(BaseModel):
    """Gemini 패치 교열용 개별 오독 교정 스니펫"""

    original_snippet: str = Field(description="원문에 실제로 존재하는 오류 구절(문맥 포함 4~15자)")
    corrected_snippet: str = Field(description="교정된 구절")
    reason: str = Field(default="OCR 오독 교정", description="간결한 교정 사유")
    severity: str = Field(default="ocr_glyph_error", description="typo | ocr_glyph_error | formatting | severe")


class PatchCaptionEntry(BaseModel):
    """통합 캡션 패치 교정 항목"""

    asset_id: str
    corrections: List[PatchOCRCorrectionItem] = Field(default_factory=list)
    corrected_caption: Optional[str] = None


class PatchArticleReport(BaseModel):
    """Gemini 패치 교열용 단일 기사 응답 스키마 (원문/본문 전체 재출력 생략)"""

    article_id: str
    headline_correction: Optional[str] = Field(default=None, description="수정이 꼭 필요한 경우 교정된 전체 표제, 아니면 null")
    subtitle_correction: Optional[str] = Field(default=None, description="수정이 꼭 필요한 경우 교정된 전체 부제, 아니면 null")
    corrections: List[PatchOCRCorrectionItem] = Field(default_factory=list)
    confidence_score: float = Field(default=1.0, ge=0.0, le=1.0)
    needs_reinspection: bool = Field(default=False)
    reinspection_reason: Optional[str] = None


class PatchPageSummary(BaseModel):
    """Gemini 패치 교열용 지면 청크 응답 스키마"""

    page_id: str
    articles_reports: List[PatchArticleReport] = Field(default_factory=list)
    captions: Optional[List[PatchCaptionEntry]] = Field(default=None, description="캡션 교정 대상이 전달된 경우만 응답")


VERIFIER_SYSTEM_PROMPT = """당신은 대한민국 과거 대학신문(1950년대~2000년대) 및 역사 기록물 디지털 아카이빙을 위한 최고 수준의 신문 교열 전문 AI입니다.
입력된 기사 텍스트는 과거 신문 활자본 스캔 이미지에서 1차 OCR 모델이 추출한 결과물입니다.
스캔 노이즈, 인쇄 잉크 번짐, 활자 마모, 단(column) 줄바꿈 등으로 인해 미세한 문자 오인식(OCR Typo/Glyph Error)이 발생할 수 있습니다.

[교열 및 검증 핵심 원칙 — 사료 원문 보존 최우선]
1. **현대 맞춤법·옛 표기·문체 교정 절대 금지 (가장 중요)**:
   - 이 문서는 역사 신문 디지털 아카이브 사료이므로, 신문에 실제 인쇄된 옛 맞춤법·옛 표기·구어체·당시 어휘·띄어쓰기를 절대 현대 표준어로 고치지 마십시오.
   - 예: `잔듸`(→잔디 금지), `-십시요`(→십시오 금지), `-읍니다`/`-읍시다`(→습니다 금지), `몇일`(→며칠 금지), `거치른`, `굴르는`, `즐겨워`, `히미한`, `뭉쿨`, `주저치`, `바드나무`, `하야`, `되여` 등은 원문 그대로 유지하십시오.
2. 명백한 기계적 OCR 오독만 최소 교정:
   - 오직 인쇄 노이즈·자모 분리·활자 획 오독으로 비단어가 된 경우(예: `'대학'`→`'대합'`, `'학보사'`→`'학보보'`, `'대학언론'`→`'대학연론'`, `'ㄱㅏ을'`→`'가을'`) 및 동일 글자/조사 중복 오독(예: `'에에'`→`'에'`)만 최소한으로 복원하십시오.
3. 원문 사실·수치 보존:
   - 본문 문장을 요약·생략·윤색하거나 아라비아 숫자·연도·인명·고유명사를 변경하지 마십시오.
4. 국한문 혼용 한자(漢字) 독음 병기 복원:
   - 본문이나 제목에 한자(漢字)가 단독으로 쓰이고 뒤에 한글 괄호 독음이 없는 경우, 문맥에 맞는 정확한 한글 독음을 괄호 병기하십시오 (예: '總學生會' ➔ '總學生會(총학생회)'). 이미 괄호 병기된 한자는 중복 병기하지 마십시오.
5. 재점검(needs_reinspection) 판정:
   - 본문 중간이 크게 누락되었거나 `[판독불가]`·`□` 등 판독 불가 문자가 남아 있어 이미지 원본 재확인이 필수적인 경우 needs_reinspection을 true로 설정하고 사유를 명시하십시오.
"""

EXAONE_PATCH_SYSTEM_PROMPT = """당신은 대한민국 과거 대학신문(1950년대~2000년대) 사료 원문을 보존하면서 명백한 기계적 OCR 오독만 복원하는 전문가입니다.

[핵심 규칙 - 사료 원문 보존 · 옛 맞춤법 교정 절대 금지]
1. 내부 추론은 2~4문장 이내로 간결하게 수행하고 즉시 JSON을 출력하십시오.
2. **옛 맞춤법·당시 표기·어휘·띄어쓰기 절대 수정 금지**: 신문에 인쇄된 그대로 보존해야 하므로 `잔듸`, `-십시요`, `-읍니다`, `몇일`, `거치른`, `굴르는`, `즐겨워`, `히미한`, `뭉쿨`, `주저치`, `바드나무`, `하야`, `되여` 등 당시 표기나 비표준 표현을 현대어로 고치지 마십시오.
3. **오직 명백한 기계적 활자 오독·탈자·중복 오독만 패치**: `'대합'`→`'대학'`, `'학보보'`→`'학보사'`, `'대학연론'`→`'대학언론'`, `'에에'`→`'에'`, 분리된 자모(`'ㄱㅏ을'`→`'가을'`)처럼 실제 활자 판독 오류임이 분명한 경우만 `corrections`에 보고하십시오.
4. 원문 전체(`verified_body_text`) 재작성 금지, 아라비아 숫자·연도·인명·한자(漢字) 변경 금지(한자 독음 괄호 병기도 불필요).
5. `[판독불가]`·`□` 문자가 남았거나 본문 누락이 의심되면 `needs_reinspection: true`로 표기하십시오."""

LOCAL_PATCH_SYSTEM_PROMPT = """당신은 1950~2000년대 한국 대학신문 OCR 원문에서 **명백한 기계적 활자 오독·인접 중복·1음절 탈자**만 복원하는 보수적 아카이브 검수기입니다.

[절대 원칙 — 원문 훼손·문체 윤색·단어 교체 금지]
1. 정상 한국어·옛 표기/활용(`-십시요`, `-읍니다`, `하야`, `새로와`, `치루`, `촛점`, `비로서`, `갖일`, `피여`, `넉넉치`, `저어도`, `-ㄹ려고`)·문학적 수필 표현·직위·인명·연도·숫자·한자(漢字)는 1글자도 바꾸지 마십시오.
2. **유의어/어휘 교체·단어 추가삭제·조사/어미 바꾸기·쉼표(`,`) 삽입/삭제·띄어쓰기 변경·한자↔한글 치환**은 절대 금지합니다.
3. 지면 마모로 끊긴 손상 조각(문장 경계 뜬 1음절, 누락 자리, `[판독불가]`, `□`, `■`, 줄바꿈 분절)을 임의로 삭제하거나 없는 단어를 추측해 메우지 마십시오.
   - 중복 제거는 **바로 인접해 같은 음절·어절이 두 번 겹친 기계적 오류**에만 허용됩니다(시적 강조·반복 부사 제외).
4. 오직 자형과 문맥으로 자명한 **기계적 활자 오독·인접 중복·1음절 탈자**(예: `대합→대학`, `학보보→학보사`, `미칠과→미술과`, `목 회을→목표를`, `4대목표에 따,→4대목표에 따라,`, `들어 들면서→들어서면서`)만 **확신도 0.90 이상**일 때 보고하십시오.
5. **자가 점검**: "혹시 어색한 문장을 매끄럽게 다듬으려는 것은 아닌가?" 확인해 조금이라도 애매하면 `corrections`에 절대 넣지 말고 `[]` + `needs_reinspection: true`로 남기십시오.
6. `review_notes`는 빈 문자열 `""`로 두고, `original_snippet`은 오류 앞뒤 **4~12자**, 각 correction에 `"confidence": 0.0~1.0`을 기재하십시오."""

_LOCAL_PATCH_GUARD_HINT = (
    "\n[로컬 모델 엄수 규칙] "
    "1) 한자(漢字)·옛 맞춤법·조사·어미·문체·쉼표·띄어쓰기·영문 괄호를 다듬거나 유의어로 바꾸지 마시오. "
    "2) `[판독불가]`·`□`·`■` 및 손상 조각을 추측해 채우거나 지우지 마시오. "
    "3) 확신도 0.90 미만이거나 고칠 활자 오독이 없으면 `corrections`를 빈 배열 `[]`로 두고 '유지/정확합니다' 등을 넣지 마시오."
)

_LOCAL_MIN_CORRECTION_CONFIDENCE = 0.88

_EXAONE_PATCH_ARTICLE_SCHEMA_HINT = """
[필수 JSON 응답 형식 - 원문 재작성 금지, 패치 전용]
반드시 아래 키를 포함한 단일 JSON 객체만 출력하십시오(마크다운 설명문·본문 전체 복사 금지):
{
  "article_id": "기사 ID 문자열",
  "headline_correction": null 또는 "수정이 꼭 필요한 경우 교정된 전체 표제",
  "subtitle_correction": null 또는 "수정이 꼭 필요한 경우 교정된 전체 부제",
  "corrections": [
    {
      "original_snippet": "원문에 실제로 존재하는 오류 구절(문맥 포함 4~15자)",
      "corrected_snippet": "교정된 구절",
      "reason": "간결한 교정 사유",
      "severity": "ocr_glyph_error",
      "confidence": 0.95
    }
  ],
  "confidence_score": 0.95,
  "needs_reinspection": false,
  "reinspection_reason": null,
  "review_notes": ""
}"""

_EXAONE_PATCH_BATCH_SCHEMA_HINT = """
[필수 JSON 응답 형식 - 원문 재작성 금지, 패치 전용]
반드시 아래 키를 포함한 단일 JSON 객체만 출력하십시오(마크다운 설명문·본문 전체 복사 금지):
{
  "page_id": "지면 ID",
  "articles_reports": [
    {
      "article_id": "기사 ID",
      "headline_correction": null,
      "subtitle_correction": null,
      "corrections": [
        {
          "original_snippet": "원문에 실제로 존재하는 오류 구절(문맥 포함 4~15자)",
          "corrected_snippet": "교정된 구절",
          "reason": "간결한 교정 사유",
          "severity": "ocr_glyph_error",
          "confidence": 0.95
        }
      ],
      "confidence_score": 0.95,
      "needs_reinspection": false,
      "reinspection_reason": null,
      "review_notes": ""
    }
  ]
}"""


def _format_exc(exc: Exception) -> str:
    msg = str(exc).strip()
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


def is_transient_api_error(exc: Exception) -> bool:
    """503, 429, 500, Timeout 등 일시적인 네트워크/API 과부하 오류인지 확인합니다."""
    if isinstance(
        exc,
        (
            TimeoutError,
            asyncio.TimeoutError,
            ConnectionError,
            httpx.TimeoutException,
            httpx.TransportError,
        ),
    ):
        return True
    msg = f"{type(exc).__name__} {exc}".lower()
    transient_indicators = [
        "503",
        "deadline expired",
        "unavailable",
        "resource_exhausted",
        "rate limit",
        "429",
        "500",
        "502",
        "504",
        "connection reset",
        "timed out",
        "timeout",
    ]
    return any(ind in msg for ind in transient_indicators)


def _is_permanent_verifier_error(exc: Exception) -> bool:
    """인증 실패(401/403), 모델 없음(404), 키 미설정 등 폴백해도 해결되지 않는 영구 오류 판별."""
    if isinstance(exc, LocalLLMUnavailableError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code if exc.response is not None else 0
        if code in {401, 402, 403, 404, 422}:
            return True
    msg = str(exc).lower()
    if isinstance(exc, ValueError) and ("exaone_api_key" in msg or "openrouter_api_key" in msg or "api 키" in msg):
        return True
    return any(k in msg for k in ("401", "403", "api_key_invalid", "unauthenticated", "permission_denied"))


class AITextVerifier:
    """Gemini 또는 LG K-EXAONE 2.5를 활용한 고정밀 신문 OCR 텍스트 검증 및 교열 엔진."""

    # 텍스트 검증용 HTTP 타임아웃 (초 / 밀리초)
    DEFAULT_TIMEOUT_MS = 120000
    EXAONE_TIMEOUT_SEC = 90.0

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        mock_mode: bool = False,
        exaone_api_key: Optional[str] = None,
        exaone_base_url: Optional[str] = None,
        exaone_reasoning_effort: Optional[str] = None,
        custom_system_prompt: Optional[str] = None,
        exaone_max_concurrency: int = 4,
        exaone_min_interval_sec: float = 1.6,
        exaone_read_timeout_sec: Optional[float] = None,
        openrouter_api_key: Optional[str] = None,
        openrouter_base_url: Optional[str] = None,
    ):
        self.api_key = api_key if api_key is not None else settings.gemini_api_key
        self.model_name = model_name or settings.verifier_model or settings.default_model
        self.exaone_api_key = exaone_api_key if exaone_api_key is not None else settings.exaone_api_key
        self.exaone_base_url = (
            (exaone_base_url if exaone_base_url is not None else settings.exaone_base_url)
            or "https://api.exaone.ai/v1"
        )
        self.openrouter_api_key = (
            openrouter_api_key
            if openrouter_api_key is not None
            else getattr(settings, "openrouter_api_key", "")
        )
        self.openrouter_base_url = (
            (
                openrouter_base_url
                if openrouter_base_url is not None
                else getattr(settings, "openrouter_base_url", OPENROUTER_DEFAULT_BASE_URL)
            )
            or OPENROUTER_DEFAULT_BASE_URL
        )
        raw_effort = (
            exaone_reasoning_effort
            if exaone_reasoning_effort is not None
            else settings.exaone_reasoning_effort
        )
        self.custom_system_prompt = (custom_system_prompt or "").strip() or None
        self.exaone_max_concurrency = max(1, int(exaone_max_concurrency))
        self.exaone_min_interval_sec = max(0.0, float(exaone_min_interval_sec))
        self.exaone_read_timeout_sec = max(
            15.0,
            float(
                exaone_read_timeout_sec
                if exaone_read_timeout_sec is not None
                else getattr(settings, "exaone_read_timeout_sec", self.EXAONE_TIMEOUT_SEC)
            ),
        )

        self.is_local = is_local_model(self.model_name)
        self.is_openrouter = (not self.is_local) and is_openrouter_model(self.model_name)
        self.provider = (
            "openrouter"
            if self.is_openrouter
            else ("exaone" if is_exaone_model(self.model_name) else "gemini")
        )
        self._exaone_model_id, self.exaone_reasoning_effort = _parse_exaone_model_and_effort(
            self.model_name, raw_effort
        )
        if self.is_local:
            # 로컬 서버: 모델 태그(:7.8b 등) 보존, 로컬 엔드포인트 사용, 호출 간격 스로틀/클라우드 동시성 미적용
            self._exaone_model_id = parse_local_model_id(self.model_name)
            self.exaone_base_url = settings.local_llm_base_url
            self.exaone_min_interval_sec = 0.0
            self.exaone_max_concurrency = max(1, int(settings.local_llm_parallel))
        elif self.is_openrouter:
            self._exaone_model_id = parse_openrouter_model_id(self.model_name)
            self.exaone_base_url = self.openrouter_base_url
            self.exaone_min_interval_sec = 0.0
            self.exaone_max_concurrency = max(4, int(exaone_max_concurrency))

        self.mock_mode = (
            mock_mode
            or ("mock" in self.model_name.lower())
            or (self.provider == "gemini" and (self.api_key or "").strip().upper() == "MOCK")
            or (self.provider == "openrouter" and (self.openrouter_api_key or "").strip().upper() == "MOCK")
        )

        self.last_usage: Optional[Dict[str, int]] = None
        self._sync_client: Optional[Any] = None
        self._async_client: Optional[Any] = None
        self._async_client_loop: Optional[Any] = None
        self._exaone_sem: Optional[asyncio.Semaphore] = None
        self._exaone_rate_lock: Optional[asyncio.Lock] = None
        self._exaone_sync_loop: Optional[Any] = None
        self._last_exaone_call_ts: Optional[float] = None
        self._exaone_cooldown_until: float = 0.0

        if self.mock_mode or self.provider != "gemini" or not self.api_key:
            self.client = None
        else:
            http_options = types.HttpOptions(timeout=self.DEFAULT_TIMEOUT_MS)
            self.client = genai.Client(api_key=self.api_key, http_options=http_options)

    def _effective_system_prompt(self, default_override: Optional[str] = None) -> str:
        return self.custom_system_prompt or default_override or VERIFIER_SYSTEM_PROMPT

    def _build_exaone_timeout(self) -> httpx.Timeout:
        return httpx.Timeout(
            connect=15.0,
            read=self.exaone_read_timeout_sec,
            write=30.0,
            pool=15.0,
        )

    def _get_sync_client(self) -> Any:
        if self._sync_client is None or getattr(self._sync_client, "is_closed", False):
            self._sync_client = httpx.Client(timeout=self._build_exaone_timeout())
        return self._sync_client

    def _get_async_client(self) -> Any:
        loop = asyncio.get_running_loop()
        if (
            self._async_client is None
            or self._async_client_loop is not loop
            or getattr(self._async_client, "is_closed", False)
        ):
            self._async_client = httpx.AsyncClient(timeout=self._build_exaone_timeout())
            self._async_client_loop = loop
        return self._async_client

    def _ensure_exaone_sync_primitives(self) -> Tuple[asyncio.Semaphore, asyncio.Lock]:
        loop = asyncio.get_running_loop()
        if self._exaone_sem is None or self._exaone_rate_lock is None or self._exaone_sync_loop is not loop:
            self._exaone_sem = asyncio.Semaphore(self.exaone_max_concurrency)
            self._exaone_rate_lock = asyncio.Lock()
            self._exaone_sync_loop = loop
        return self._exaone_sem, self._exaone_rate_lock

    async def _wait_exaone_rate_interval(self, rate_lock: asyncio.Lock) -> None:
        async with rate_lock:
            now = time.monotonic()
            target_ts = now
            if self.exaone_min_interval_sec > 0.0 and self._last_exaone_call_ts is not None:
                target_ts = max(target_ts, self._last_exaone_call_ts + self.exaone_min_interval_sec)
            if self._exaone_cooldown_until > now:
                target_ts = max(target_ts, self._exaone_cooldown_until)
            if target_ts > now:
                await asyncio.sleep(target_ts - now)
            self._last_exaone_call_ts = time.monotonic()

    def close(self) -> None:
        if self._sync_client is not None and hasattr(self._sync_client, "close"):
            try:
                self._sync_client.close()
            except Exception:
                pass
        self._sync_client = None

    async def aclose(self) -> None:
        if self._async_client is not None and hasattr(self._async_client, "aclose"):
            try:
                await self._async_client.aclose()
            except Exception:
                pass
        self._async_client = None
        self._async_client_loop = None

    def _ensure_client(self) -> genai.Client:
        if self.client is None:
            if not self.api_key:
                raise ValueError("Gemini API 키가 설정되지 않았습니다.")
            http_options = types.HttpOptions(timeout=self.DEFAULT_TIMEOUT_MS)
            self.client = genai.Client(api_key=self.api_key, http_options=http_options)
        return self.client

    def _wrap_net_error(self, err: Exception) -> Exception:
        """로컬 서버 연결 거부/연결 타임아웃은 폴백 대상 오류(LocalLLMUnavailableError)로 변환합니다."""
        if self.is_local and isinstance(err, (httpx.ConnectError, httpx.ConnectTimeout)):
            wrapped = LocalLLMUnavailableError(
                f"로컬 LLM 서버({self.exaone_base_url})에 연결할 수 없습니다: {_format_exc(err)}"
            )
            wrapped.__cause__ = err
            return wrapped
        return err

    def _is_openai_compat(self) -> bool:
        return self.provider in {"exaone", "openrouter"}

    def _ensure_exaone_key(self) -> str:
        if self.is_local:
            return "ollama"  # 로컬 서버는 키가 필요 없으며, 더미 Bearer 값만 전송
        if self.is_openrouter:
            key = (self.openrouter_api_key or "").strip()
            if not key:
                raise ValueError(
                    "OPENROUTER_API_KEY가 설정되지 않았습니다. [⚙️ AI 모델 · 설정] 탭 또는 .env 파일에서 OpenRouter API 키를 설정해주세요."
                )
            return key
        key = (self.exaone_api_key or "").strip()
        if not key:
            raise ValueError(
                "EXAONE_API_KEY가 설정되지 않았습니다. docs.exaone.ai에서 무료 API 키를 발급받아 설정해주세요."
            )
        return key

    def _clean_json_text(self, text: str) -> str:
        """<think> 추론 블록, 마크다운 코드펜스 및 JSON 앞뒤 잡음을 정제합니다."""
        cleaned = (text or "").strip()
        # EXAONE/추론 모델이 본문에 <think>...</think>를 포함한 경우 제거
        cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL | re.IGNORECASE).strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
            cleaned = re.sub(r"\n?```$", "", cleaned)
        cleaned = cleaned.strip()

        # 앞뒤에 부가 설명문이 붙은 경우 첫 '{' ~ 마지막 '}' 추출
        if not cleaned.startswith("{"):
            first = cleaned.find("{")
            last = cleaned.rfind("}")
            if first != -1 and last > first:
                cleaned = cleaned[first : last + 1]
        # 로컬 소형 모델이 자주 남기는 후행 쉼표(trailing comma) 복구
        cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
        return cleaned.strip()

    def _build_exaone_payload(
        self,
        system_prompt: str,
        user_content: str,
        max_tokens: int,
        include_response_format: bool = True,
        stream: bool = False,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self._exaone_model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "reasoning_effort": normalize_exaone_effort(self.exaone_reasoning_effort),
            "max_tokens": max_tokens,
            "temperature": 0.0 if self.is_local else 0.1,
        }
        if self.is_local:
            low_id = self._exaone_model_id.lower()
            if any(tag in low_id for tag in ("gemma4", "qwen3.5")):
                # Gemma 4 / Qwen 3.5 하이브리드 추론 모델은 기본 추론이 과다 발생하므로 비추론("none") 고정
                payload["reasoning_effort"] = "none"
            else:
                payload.pop("reasoning_effort", None)  # 비추론 로컬 모델에는 불필요
        elif self.is_openrouter:
            payload.pop("reasoning_effort", None)
            provider_cfg = get_openrouter_provider_routing(self._exaone_model_id)
            if provider_cfg is not None:
                payload["provider"] = provider_cfg
        if include_response_format:
            payload["response_format"] = {"type": "json_object"}
        if stream:
            payload["stream"] = True
            if self.is_local or self.is_openrouter:
                # 로컬 서버/OpenRouter는 명시 요청 시 스트리밍 마지막 청크에 토큰 사용량을 포함
                payload["stream_options"] = {"include_usage": True}
        return payload

    @staticmethod
    def _init_sse_state() -> Dict[str, Any]:
        return {"content_parts": [], "reasoning_parts": [], "usage": {}}

    @staticmethod
    def _consume_sse_line(raw_line: str, state: Dict[str, Any]) -> bool:
        """OpenAI 호환 SSE `data:` 한 줄을 파싱해 누적하고 `[DONE]` 여부를 반환합니다."""
        line = (raw_line or "").strip()
        if not line or not line.startswith("data:"):
            return False
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            return True
        try:
            obj = json.loads(data_str)
        except Exception:
            return False
        if not isinstance(obj, dict):
            return False
        if isinstance(obj.get("usage"), dict):
            state["usage"] = obj["usage"]
        choices = obj.get("choices") or []
        if choices:
            c0 = choices[0] or {}
            delta = c0.get("delta") or c0.get("message") or {}
            rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
            cc = delta.get("content") or ""
            if rc:
                state["reasoning_parts"].append(rc)
            if cc:
                state["content_parts"].append(cc)
        return False

    def _finalize_sse_state(self, state: Dict[str, Any]) -> Tuple[str, Dict[str, int]]:
        synthetic = {
            "choices": [
                {
                    "message": {
                        "content": "".join(state["content_parts"]),
                        "reasoning_content": "".join(state["reasoning_parts"]),
                    }
                }
            ],
            "usage": state.get("usage") or {},
        }
        return self._extract_exaone_response(synthetic)

    @staticmethod
    def _parse_retry_after(headers: Any, default_delay: float) -> float:
        try:
            raw = headers.get("Retry-After") or headers.get("retry-after")
            if raw is not None:
                return max(0.5, min(float(raw), 20.0))
        except Exception:
            pass
        return min(default_delay, 20.0)

    def _extract_exaone_response(self, data: Dict[str, Any]) -> Tuple[str, Dict[str, int]]:
        choices = data.get("choices") or []
        if not choices:
            raise ValueError(f"K-EXAONE 응답에 choices가 비어 있습니다: {data}")
        message = choices[0].get("message") or {}
        content = (message.get("content") or "").strip()
        if not content:
            has_reasoning = bool(message.get("reasoning_content"))
            if has_reasoning:
                raise ValueError(
                    "K-EXAONE 응답의 content가 비어 있습니다(추론 토큰으로 max_tokens 소진 가능성)."
                )
            raise ValueError("K-EXAONE 응답 본문(content)이 비어 있습니다.")

        raw_usage = data.get("usage") or {}
        p_tok = int(raw_usage.get("prompt_tokens", 0) or 0)
        o_tok = int(raw_usage.get("completion_tokens", 0) or raw_usage.get("output_tokens", 0) or 0)
        t_tok = int(raw_usage.get("total_tokens", p_tok + o_tok) or (p_tok + o_tok))
        usage_info = {
            "prompt_tokens": p_tok,
            "output_tokens": o_tok,
            "total_tokens": t_tok,
        }
        self.last_usage = usage_info
        return content, usage_info

    def _build_openai_compat_headers(self, api_key: str) -> Dict[str, str]:
        if self.is_openrouter:
            return build_openrouter_headers(api_key)
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    def _call_exaone_sync(
        self,
        system_prompt: str,
        user_content: str,
        max_tokens: int = 16384,
    ) -> Tuple[str, Dict[str, int]]:
        api_key = self._ensure_exaone_key()
        url = f"{self.exaone_base_url.rstrip('/')}/chat/completions"
        headers = self._build_openai_compat_headers(api_key)
        include_rf = True
        delay = 4.0

        client = self._get_sync_client()
        use_stream = hasattr(client, "stream")
        for attempt in range(1, 6):
            payload = self._build_exaone_payload(
                system_prompt=system_prompt,
                user_content=user_content,
                max_tokens=max_tokens,
                include_response_format=include_rf,
                stream=use_stream,
            )
            try:
                if use_stream:
                    sse_state = self._init_sse_state()
                    with client.stream("POST", url, headers=headers, json=payload) as resp:
                        if resp.status_code >= 400:
                            err_body = resp.read().decode("utf-8", errors="replace")
                            if resp.status_code == 400 and include_rf and "response_format" in err_body.lower():
                                logger.warning("[AITextVerifier/EXAONE] response_format 미지원 응답 -> 제거 후 재시도")
                                include_rf = False
                                continue
                            if resp.status_code == 429 and attempt < 5:
                                wait_s = self._parse_retry_after(resp.headers, delay) * random.uniform(0.85, 1.15)
                                logger.warning(
                                    f"[AITextVerifier/EXAONE] HTTP 429 레이트 리밋. {wait_s:.1f}초 후 재시도 ({attempt}/5)..."
                                )
                            elif resp.status_code in {500, 502, 503, 504} and attempt < 2:
                                wait_s = self._parse_retry_after(resp.headers, delay) * random.uniform(0.85, 1.15)
                                logger.warning(
                                    f"[AITextVerifier/EXAONE] HTTP {resp.status_code} 일시적 오류. {wait_s:.1f}초 후 재시도..."
                                )
                            else:
                                resp.raise_for_status()
                        else:
                            for line in resp.iter_lines():
                                if self._consume_sse_line(line, sse_state):
                                    break
                            return self._finalize_sse_state(sse_state)

                    time.sleep(wait_s)
                    delay = min(delay * 2.0, 20.0)
                    continue

                resp = client.post(url, headers=headers, json=payload)
                if resp.status_code == 400 and include_rf and "response_format" in resp.text.lower():
                    logger.warning("[AITextVerifier/EXAONE] response_format 미지원 응답 -> 제거 후 재시도")
                    include_rf = False
                    continue
                if resp.status_code == 429 and attempt < 5:
                    wait_s = self._parse_retry_after(resp.headers, delay) * random.uniform(0.85, 1.15)
                    logger.warning(
                        f"[AITextVerifier/EXAONE] HTTP 429 레이트 리밋. {wait_s:.1f}초 후 재시도 ({attempt}/5)..."
                    )
                    time.sleep(wait_s)
                    delay = min(delay * 2.0, 20.0)
                    continue
                if resp.status_code in {500, 502, 503, 504} and attempt < 2:
                    wait_s = self._parse_retry_after(resp.headers, delay) * random.uniform(0.85, 1.15)
                    logger.warning(
                        f"[AITextVerifier/EXAONE] HTTP {resp.status_code} 일시적 오류. {wait_s:.1f}초 후 재시도..."
                    )
                    time.sleep(wait_s)
                    delay = min(delay * 2.0, 20.0)
                    continue
                resp.raise_for_status()
                return self._extract_exaone_response(resp.json())
            except (httpx.TimeoutException, httpx.TransportError) as net_err:
                if attempt < 2:
                    wait_s = delay * random.uniform(0.85, 1.15)
                    logger.warning(
                        f"[AITextVerifier/EXAONE] 네트워크/타임아웃({_format_exc(net_err)}). {wait_s:.1f}초 후 1회 재시도..."
                    )
                    time.sleep(wait_s)
                    delay = min(delay * 2.0, 20.0)
                else:
                    raise self._wrap_net_error(net_err)

        raise RuntimeError("K-EXAONE 2.5 API 호출이 재시도 횟수를 초과하여 실패했습니다.")

    async def _call_exaone_async(
        self,
        system_prompt: str,
        user_content: str,
        max_tokens: int = 16384,
    ) -> Tuple[str, Dict[str, int]]:
        api_key = self._ensure_exaone_key()
        url = f"{self.exaone_base_url.rstrip('/')}/chat/completions"
        headers = self._build_openai_compat_headers(api_key)
        include_rf = True
        delay = 4.0
        sem, rate_lock = self._ensure_exaone_sync_primitives()
        client = self._get_async_client()
        use_stream = hasattr(client, "stream")

        for attempt in range(1, 6):
            payload = self._build_exaone_payload(
                system_prompt=system_prompt,
                user_content=user_content,
                max_tokens=max_tokens,
                include_response_format=include_rf,
                stream=use_stream,
            )
            retry_sleep: Optional[float] = None
            try:
                # 재시도 sleep 동안 세마포어를 점유하지 않도록 HTTP 호출 구간만 세마포어로 보호
                async with sem:
                    await self._wait_exaone_rate_interval(rate_lock)
                    if use_stream:
                        sse_state = self._init_sse_state()
                        async with client.stream("POST", url, headers=headers, json=payload) as resp:
                            if resp.status_code >= 400:
                                err_body = (await resp.aread()).decode("utf-8", errors="replace")
                                if resp.status_code == 400 and include_rf and "response_format" in err_body.lower():
                                    logger.warning("[AITextVerifier/EXAONE] 비동기 response_format 미지원 응답 -> 제거 후 재시도")
                                    include_rf = False
                                    continue
                                if resp.status_code == 429 and attempt < 5:
                                    retry_sleep = self._parse_retry_after(resp.headers, delay) * random.uniform(0.85, 1.15)
                                    self._exaone_cooldown_until = max(
                                        self._exaone_cooldown_until,
                                        time.monotonic() + retry_sleep,
                                    )
                                    logger.warning(
                                        f"[AITextVerifier/EXAONE] 비동기 HTTP 429 레이트 리밋. {retry_sleep:.1f}초 후 재시도 ({attempt}/5)..."
                                    )
                                elif resp.status_code in {500, 502, 503, 504} and attempt < 2:
                                    retry_sleep = self._parse_retry_after(resp.headers, delay) * random.uniform(0.85, 1.15)
                                    logger.warning(
                                        f"[AITextVerifier/EXAONE] 비동기 HTTP {resp.status_code} 일시적 오류. {retry_sleep:.1f}초 후 재시도..."
                                    )
                                else:
                                    resp.raise_for_status()
                            else:
                                async for line in resp.aiter_lines():
                                    if self._consume_sse_line(line, sse_state):
                                        break
                                return self._finalize_sse_state(sse_state)
                    else:
                        resp = await client.post(url, headers=headers, json=payload)
                        if resp.status_code == 400 and include_rf and "response_format" in resp.text.lower():
                            logger.warning("[AITextVerifier/EXAONE] 비동기 response_format 미지원 응답 -> 제거 후 재시도")
                            include_rf = False
                            continue
                        if resp.status_code == 429 and attempt < 5:
                            retry_sleep = self._parse_retry_after(resp.headers, delay) * random.uniform(0.85, 1.15)
                            self._exaone_cooldown_until = max(
                                self._exaone_cooldown_until,
                                time.monotonic() + retry_sleep,
                            )
                            logger.warning(
                                f"[AITextVerifier/EXAONE] 비동기 HTTP 429 레이트 리밋. {retry_sleep:.1f}초 후 재시도 ({attempt}/5)..."
                            )
                        elif resp.status_code in {500, 502, 503, 504} and attempt < 2:
                            retry_sleep = self._parse_retry_after(resp.headers, delay) * random.uniform(0.85, 1.15)
                            logger.warning(
                                f"[AITextVerifier/EXAONE] 비동기 HTTP {resp.status_code} 일시적 오류. {retry_sleep:.1f}초 후 재시도..."
                            )
                        else:
                            resp.raise_for_status()
                            return self._extract_exaone_response(resp.json())
            except (httpx.TimeoutException, httpx.TransportError) as net_err:
                if attempt < 2:
                    retry_sleep = delay * random.uniform(0.85, 1.15)
                    logger.warning(
                        f"[AITextVerifier/EXAONE] 비동기 네트워크/타임아웃({_format_exc(net_err)}). {retry_sleep:.1f}초 후 1회 재시도..."
                    )
                else:
                    raise self._wrap_net_error(net_err)

            if retry_sleep is not None:
                await asyncio.sleep(retry_sleep)
                delay = min(delay * 2.0, 20.0)

        raise RuntimeError("K-EXAONE 2.5 비동기 API 호출이 재시도 횟수를 초과하여 실패했습니다.")

    @staticmethod
    def _apply_patch_to_span(text: str, orig: str, corr: str) -> Tuple[str, bool]:
        """원문 내 고유 오탈자 구간을 안전하게 치환합니다(1회 직접/공백정규화 고유 매칭)."""
        if not text or not orig or orig == corr:
            return text, False
        occ = text.count(orig)
        if occ == 1 or (occ > 1 and len(orig) >= 4):
            return text.replace(orig, corr, 1), True
        compact_orig = re.sub(r"\s+", "", orig)
        if len(compact_orig) >= 4:
            ws_pat = r"\s+".join(re.escape(part) for part in orig.split())
            if ws_pat:
                matches = list(re.finditer(ws_pat, text))
                if len(matches) == 1:
                    m = matches[0]
                    return text[: m.start()] + corr + text[m.end() :], True
        return text, False

    _ARCHAIC_PAIRS = (
        ("십시요", "십시오"),
        ("읍니다", "습니다"),
        ("읍시다", "습시다"),
        ("듸", "디"),
        ("몇일", "며칠"),
        ("거치른", "거친"),
        ("굴르는", "구르는"),
        ("즐겨워", "즐거워"),
        ("히미", "희미"),
        ("뭉쿨", "뭉클"),
        ("주저치", "주저하지"),
        ("바드나무", "버드나무"),
        ("저어도", "적어도"),
        ("하야", "하여"),
        ("되여", "되어"),
        ("촛점", "초점"),
        ("비로서", "비로소"),
        ("갖일", "가질"),
        ("갖일", "갖질"),
        ("갖일", "갖을"),
        ("셋방", "세방"),
        ("바램", "바람"),
        ("피여", "피어"),
        ("새로와", "새로워"),
        ("치루", "치르"),
        ("넉넉치", "넉넉하지"),
        ("볼려고", "보려고"),
        ("할려는", "하려는"),
    )
    _HARD_BLOCK_REASON_KWS = (
        "맞춤법",
        "표준어",
        "비표준",
        "활용형",
        "관형사형",
        "두음법칙",
        "띄어쓰기",
        "현대어",
        "윤색",
        "가독성",
        "시제 일관성",
        "한글로",
        "한글 표기",
        "정확합니다",
        "정확한 표기",
        "흐름",
        "자연화",
        "자연스러움",
        "자연스러운",
        "자연",
        "간결",
        "의미 명확",
        "명확성",
        "문맥 이해",
        "괄호 제거",
        "확신 부족",
        "확신도 부족",
        "확신이 낮",
        "확신 낮",
        "확신 없음",
        "단정 어렵",
        "판단 유보",
        "유지",
        "가능성",
        "추측",
        "표현 수정",
        "쉼표",
        "문장 부호",
    )
    _SOFT_STYLE_REASON_KWS = ("추정", "어휘", "문체", "완성", "보완")
    _DOUBLE_JOSA_REGEX = re.compile(r"(에을|을를|에게를|의에|이가|은는|와과|으로를)")
    _REDUPLICATED_ADVERB_REGEX = re.compile(
        r"(고루고루|골고루|하나하나|차근차근|서로서로|구석구석|미리미리|누구누구|도란도란|새록새록|자꾸자꾸)"
    )

    @staticmethod
    def _strip_punct_ws(text: str) -> str:
        return re.sub(r"[\s,\.\·'\"「」『』()\[\]?!:;~\-]", "", text or "")

    @staticmethod
    def _has_repeated_unit(text: str) -> bool:
        if re.search(r"([^\s])\s*\1", text):
            return True
        toks = re.findall(r"[가-힣]+", text)
        return any(
            toks[i] and toks[i + 1] and (toks[i] == toks[i + 1] or toks[i][0] == toks[i + 1][0])
            for i in range(len(toks) - 1)
        )

    @staticmethod
    def _is_pure_subsequence_deletion(longer: str, shorter: str) -> bool:
        if len(longer) <= len(shorter) or not shorter:
            return False
        it = iter(longer)
        return all(ch in it for ch in shorter)

    @classmethod
    def _is_disallowed_orthography_change(cls, orig: str, corr: str, reason: str = "") -> bool:
        """
        역사 신문 사료 보존을 위해 옛 맞춤법/표준어/띄어쓰기/쉼표/윤색/손상 삭제 교정을 차단합니다.
        오직 명백한 기계적 OCR 활자 오독·탈자·인접 중복 오독만 허용합니다.
        """
        o = (orig or "").strip()
        c = (corr or "").strip()
        if not o or o == c:
            return False

        # 0-A. 빈 문자열 삭제 시도 차단 (정상 구절/문장 삭제 방지)
        if not c:
            return True

        # 숫자/연도 변경 시도는 조용히 무시하지 않고 _sanitize_report(hard_block=True) 차단을 위해 통과
        if re.findall(r"\d+", o) != re.findall(r"\d+", c):
            return False

        # 0-B. 긴 구절(>=30자)을 절반 미만으로 잘라내는 축약/삭제 시도 차단
        if len(o) >= 30 and len(c) < len(o) * 0.5:
            return True

        # 0-C. [판독불가]·□·■ 등 훼손 마커 추측 채우기/삭제 및 문단 줄바꿈(\n) 통합 차단
        if "\n" in o:
            return True
        for marker in ("[판독불가]", "□", "■", "\ufffd"):
            if o.count(marker) > c.count(marker):
                return True

        # 0-D. 원문 한자(漢字) <-> 한글 임의 치환/탈락 및 다중 한자 유의어 교체 차단
        o_hanja = re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]", o)
        c_hanja = re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]", c)
        if o_hanja and len(o_hanja) > len(c_hanja):
            o_hangul = len(re.findall(r"[가-힣]", o))
            c_hangul = len(re.findall(r"[가-힣]", c))
            if not (set(o_hanja) == set(c_hanja) and c_hangul <= o_hangul):
                return True
        if len(c_hanja) > len(o_hanja):
            return True
        if len(o_hanja) >= 2 and len(c_hanja) >= 2:
            diff_o = set(o_hanja) - set(c_hanja)
            diff_c = set(c_hanja) - set(o_hanja)
            if len(diff_o) >= 2 and len(diff_c) >= 2 and len(diff_o) == len(diff_c):
                return True

        # 0-E. 원문 영문 괄호 표기 등 영단어 삭제 차단
        o_latin = re.findall(r"[A-Za-z]{2,}", o)
        if o_latin and len(re.findall(r"[A-Za-z]{2,}", c)) < len(o_latin):
            return True

        # 1. 단순 띄어쓰기·쉼표/문장부호만 달라지는 편집 차단
        o_comp = cls._strip_punct_ws(o)
        c_comp = cls._strip_punct_ws(c)
        if re.sub(r"\s+", "", o) == re.sub(r"\s+", "", c) or o_comp == c_comp:
            return True

        # 2. 교정 사유 자체가 맞춤법/표준어/문체/한글화/유지/확신부족인 경우 차단
        r_low = (reason or "").lower()
        if any(kw in r_low for kw in cls._HARD_BLOCK_REASON_KWS):
            return True
        if any(kw in r_low for kw in cls._SOFT_STYLE_REASON_KWS):
            if "오독" not in r_low and "탈자" not in r_low and "중복" not in r_low:
                return True

        # 3. 옛 표기·반복 부사·시적 병치 축소·직위/조사 변형 차단
        for old_tok, new_tok in cls._ARCHAIC_PAIRS:
            if old_tok in o and new_tok in c and old_tok not in c:
                return True
        if cls._REDUPLICATED_ADVERB_REGEX.search(o) and not cls._REDUPLICATED_ADVERB_REGEX.search(c):
            return True
        if re.search(r"([가-힣]{1,3}),\s*\1,", o) and not re.search(r"([가-힣]{1,3}),\s*\1,", c):
            return True
        if ("학장" in o and "총" in c and "총" not in o) or ("박대" in o and "박정희" in c):
            return True
        if "的으로" in o and ("的로" in c or c.endswith("的")):
            return True
        if ("면서" in o and "며" in c and "면서" not in c) or ("인지" in o and "임을" in c):
            return True

        # 4. 손상 원문 뜬 음절/비중복 한글 순수 삭제 차단 (인접 중복·이중 조사는 허용)
        if cls._is_pure_subsequence_deletion(o_comp, c_comp):
            if not cls._has_repeated_unit(o) and not cls._DOUBLE_JOSA_REGEX.search(o):
                return True

        # 5. 과도한 의역/재작성(유사도 0.58 미만) 및 무리한 단어 보충(3자 이상 팽창) 차단
        ratio = difflib.SequenceMatcher(None, o_comp, c_comp).ratio()
        if len(o_comp) >= 7 and ratio < 0.58:
            return True
        if len(c_comp) - len(o_comp) >= 3 and len(o_comp) >= 5:
            return True

        return False

    def _apply_patch_corrections(
        self,
        article: Article,
        data: Dict[str, Any],
        norm_corrs: List[Dict[str, Any]],
    ) -> Tuple[str, Optional[str], str, List[Dict[str, Any]]]:
        """패치 전용 응답(verified_body_text 생략)을 원문에 안전하게 적용해 완성 텍스트를 복원합니다."""
        headline = article.headline
        headline_corr_raw = data.get("headline_correction") or data.get("verified_headline")
        headline_corr = str(headline_corr_raw).strip() if str(headline_corr_raw or "").strip() else ""
        if headline_corr and headline_corr != (article.headline or "").strip():
            if self._is_disallowed_orthography_change(article.headline or "", headline_corr, "표제 교정"):
                logger.info(
                    f"[Verifier/Guard] 옛 표기/맞춤법 표제 교정 차단(원문 유지): {article.headline!r} -> {headline_corr!r}"
                )
            else:
                headline = headline_corr

        subtitle = article.subtitle
        sub_corr_raw = data.get("subtitle_correction") or data.get("verified_subtitle")
        sub_corr = str(sub_corr_raw).strip() if str(sub_corr_raw or "").strip() else ""
        if sub_corr and sub_corr != (article.subtitle or "").strip():
            if self._is_disallowed_orthography_change(article.subtitle or "", sub_corr, "부제 교정"):
                logger.info(
                    f"[Verifier/Guard] 옛 표기/맞춤법 부제 교정 차단(원문 유지): {article.subtitle!r} -> {sub_corr!r}"
                )
            else:
                subtitle = sub_corr

        body = article.body_text

        applied_corrs: List[Dict[str, Any]] = []
        for item in norm_corrs:
            orig = item["original_snippet"]
            corr = item["corrected_snippet"]
            reason = item.get("reason", "")
            if not orig or orig == corr:
                continue

            # 옛 맞춤법·표준어·띄어쓰기 현대화 교정은 원문 보존을 위해 자동 적용 차단
            if self._is_disallowed_orthography_change(orig, corr, reason):
                logger.info(f"[Verifier/Guard] 옛 표기/맞춤법 교정 차단(원문 유지): {orig!r} -> {corr!r} ({reason})")
                continue

            new_body, ok_b = self._apply_patch_to_span(body, orig, corr)
            if ok_b:
                body = new_body
                applied_corrs.append(item)
                continue

            new_hl, ok_h = self._apply_patch_to_span(headline, orig, corr)
            if ok_h:
                headline = new_hl
                applied_corrs.append(item)
                continue

            if subtitle:
                new_sub, ok_s = self._apply_patch_to_span(subtitle, orig, corr)
                if ok_s:
                    subtitle = new_sub
                    applied_corrs.append(item)
                    continue

            # 숫자/연도 변경 시도는 원문 매칭 여부와 무관하게 _sanitize_report 차단을 위해 보존
            if re.findall(r"\d+", orig) != re.findall(r"\d+", corr):
                applied_corrs.append(item)

        return headline, subtitle, body, applied_corrs

    def _normalize_report_dict(self, data: Dict[str, Any], article: Article) -> Dict[str, Any]:
        """외부 모델(K-EXAONE 패치/전체 응답 등)의 필드를 정규화하고 원문에 패치를 반영합니다."""
        d = dict(data)
        d.setdefault("article_id", article.id)
        d.setdefault("original_headline", article.headline)
        d.setdefault("original_subtitle", article.subtitle)
        d.setdefault("original_body_text", article.body_text)

        raw_corrs = d.get("corrections")
        if not isinstance(raw_corrs, list):
            raw_corrs = []
        norm_corrs = []
        for item in raw_corrs:
            if isinstance(item, dict):
                if self.is_local and item.get("confidence") is not None:
                    try:
                        if float(item["confidence"]) < _LOCAL_MIN_CORRECTION_CONFIDENCE:
                            logger.info(
                                f"[Verifier/Guard] 낮은 확신도({item['confidence']}) 로컬 교정 제외: {item.get('original_snippet')!r}"
                            )
                            continue
                    except (TypeError, ValueError):
                        pass
                orig_s = item.get("original_snippet")
                if orig_s is None:
                    orig_s = item.get("original", "")
                corr_s = item.get("corrected_snippet")
                if corr_s is None:
                    corr_s = item.get("corrected", "")
                norm_corrs.append({
                    "original_snippet": str(orig_s or ""),
                    "corrected_snippet": str(corr_s or ""),
                    "reason": str(item.get("reason", "문맥 오탈자 교정")),
                    "severity": str(item.get("severity", "ocr_glyph_error") or "ocr_glyph_error"),
                })

        has_full_body = bool(str(d.get("verified_body_text") or "").strip())
        if not has_full_body:
            hl, sub, body, kept_corrs = self._apply_patch_corrections(article, d, norm_corrs)
            d["verified_headline"] = hl
            d["verified_subtitle"] = sub
            d["verified_body_text"] = body
            norm_corrs = kept_corrs
        else:
            if not str(d.get("verified_headline") or "").strip():
                d["verified_headline"] = article.headline
            if d.get("verified_subtitle") is None and article.subtitle:
                d["verified_subtitle"] = article.subtitle

        d["corrections"] = norm_corrs
        d["corrections_count"] = len(norm_corrs)

        changed = (
            d["verified_headline"] != article.headline
            or d["verified_body_text"] != article.body_text
            or d.get("verified_subtitle") != article.subtitle
            or len(norm_corrs) > 0
        )
        if "has_corrections" not in d or not has_full_body or len(norm_corrs) > 0:
            d["has_corrections"] = changed or bool(d.get("has_corrections"))

        try:
            conf = float(d.get("confidence_score", 1.0))
            d["confidence_score"] = max(0.0, min(1.0, conf))
        except (TypeError, ValueError):
            d["confidence_score"] = 1.0

        d.setdefault("needs_reinspection", False)
        d.setdefault("review_notes", "")
        return d

    @staticmethod
    def _normalize_report_texts(rep: ArticleVerificationReport) -> ArticleVerificationReport:
        if rep.verified_headline:
            rep.verified_headline = normalize_ocr_text(rep.verified_headline) or rep.verified_headline
        if rep.verified_subtitle:
            rep.verified_subtitle = normalize_ocr_text(rep.verified_subtitle)
        if rep.verified_body_text:
            rep.verified_body_text = normalize_ocr_text(rep.verified_body_text) or rep.verified_body_text
        return rep

    def _parse_article_report(
        self,
        raw_text: str,
        article: Article,
        usage_info: Dict[str, int],
    ) -> ArticleVerificationReport:
        cleaned_json = self._clean_json_text(raw_text or "{}")
        parsed = json.loads(cleaned_json)
        if self.provider == "gemini" and isinstance(parsed, dict) and parsed.get("verified_body_text"):
            rep = ArticleVerificationReport.model_validate(parsed)
        else:
            rep = ArticleVerificationReport.model_validate(
                self._normalize_report_dict(parsed, article)
            )
        rep = self._normalize_report_texts(rep)
        rep.usage = usage_info
        return self._sanitize_report(rep, article)

    def _build_gemini_verifier_config(
        self,
        system_instruction: str,
        response_schema: Any = None,
        max_output_tokens: int = 8192,
    ) -> types.GenerateContentConfig:
        """Gemini 2차 교열 호출용 config를 생성합니다 (Thinking 비활성화 및 ServiceTier 적용)."""
        kwargs: Dict[str, Any] = {
            "system_instruction": system_instruction,
            "response_mime_type": "application/json",
            "temperature": 0.1,
            "max_output_tokens": max_output_tokens,
        }
        if response_schema is not None:
            kwargs["response_schema"] = response_schema

        tier = (getattr(settings, "service_tier", "flex") or "").strip().lower()
        if tier and tier != "standard":
            service_tier_cls = getattr(types, "ServiceTier", None)
            if service_tier_cls is not None:
                tier_enum = getattr(service_tier_cls, tier.upper(), None)
                kwargs["service_tier"] = tier_enum if tier_enum is not None else tier
            else:
                kwargs["service_tier"] = tier

        m_low = (self.model_name or "").lower()
        thinking_cls = getattr(types, "ThinkingConfig", None)
        if thinking_cls is not None:
            if any(p in m_low for p in ("gemini-4-", "gemini-3.", "gemini-3-")):
                level_enum_cls = getattr(types, "ThinkingLevel", None)
                if level_enum_cls is not None:
                    min_enum = getattr(level_enum_cls, "MINIMAL", None) or getattr(level_enum_cls, "LOW", None)
                    if min_enum is not None:
                        kwargs["thinking_config"] = thinking_cls(thinking_level=min_enum)
            elif "gemini-2.5-" in m_low:
                kwargs["thinking_config"] = thinking_cls(thinking_budget=0)

        return types.GenerateContentConfig(**kwargs)

    def _mock_verify(self, article: Article) -> ArticleVerificationReport:
        # Mock 검증 시뮬레이션
        corrections = []
        body_text = article.body_text
        if "대합의" in body_text:
            corrections.append(
                OCRCorrectionItem(
                    original_snippet="대합의",
                    corrected_snippet="대학의",
                    reason="잉크 번짐으로 인한 '대학' -> '대합' 오독 교정",
                    severity="ocr_glyph_error",
                )
            )
            body_text = body_text.replace("대합의", "대학의")

        return ArticleVerificationReport(
            article_id=article.id,
            original_headline=article.headline,
            verified_headline=article.headline,
            original_subtitle=article.subtitle,
            verified_subtitle=article.subtitle,
            original_body_text=article.body_text,
            verified_body_text=body_text,
            has_corrections=len(corrections) > 0,
            corrections_count=len(corrections),
            corrections=corrections,
            confidence_score=0.98 if len(corrections) > 0 else 1.0,
            needs_reinspection=False,
            review_notes="모의 검증 완료",
            usage={"prompt_tokens": 400, "output_tokens": 150, "total_tokens": 550},
        )

    def _sanitize_report(self, report: ArticleVerificationReport, article: Article) -> ArticleVerificationReport:
        """
        교열 안전 가드레일 (Hard Block vs Soft Flag 이원화):
        1) Hard Block (원문 유지 + 재검수 플래그):
           - 개별 교정 항목 및 원문-교정본 전체에서의 아라비아 숫자/연도 변조 감지
           - 80자 이상 기사 본문의 요약/생략(길이 82% 미만 급감) 및 과도 확장(145% 초과) 환각 감지
        2) Soft Flag (안전한 활자 교정본은 반영하되 사람 검수 플래그만 부착):
           - `[판독불가]` 또는 `□` 훼손 마커 잔존 감지
        """
        hard_reasons: List[str] = []
        soft_reasons: List[str] = []

        # 1-A. corrections 목록 내 숫자 변경 및 옛 표기/맞춤법 현대화 교정 검사
        for c in report.corrections:
            orig_nums = re.findall(r"\d+", c.original_snippet)
            corr_nums = re.findall(r"\d+", c.corrected_snippet)
            if orig_nums != corr_nums:
                c.severity = "sensitive_number_change"
                hard_reasons.append(
                    f"숫자/연도 변경 감지: '{c.original_snippet}' ➔ '{c.corrected_snippet}'"
                )
            elif self._is_disallowed_orthography_change(c.original_snippet, c.corrected_snippet, c.reason):
                hard_reasons.append(
                    f"옛 표기/맞춤법 현대화 교정 차단: '{c.original_snippet}' ➔ '{c.corrected_snippet}'"
                )

        # 1-B. 원문 vs 교정본 표제/부제/본문 전체 숫자 시퀀스 대조 (은밀한 숫자 변조 차단)
        orig_hl_nums = re.findall(r"\d+", article.headline or "")
        ver_hl_nums = re.findall(r"\d+", report.verified_headline or "")
        orig_sub_nums = re.findall(r"\d+", article.subtitle or "")
        ver_sub_nums = re.findall(r"\d+", report.verified_subtitle or "")
        orig_body_nums = re.findall(r"\d+", article.body_text or "")
        ver_body_nums = re.findall(r"\d+", report.verified_body_text or "")
        if (orig_hl_nums != ver_hl_nums) or (orig_sub_nums != ver_sub_nums) or (orig_body_nums != ver_body_nums):
            if not any("숫자/연도 변경 감지" in s for s in hard_reasons):
                hard_reasons.append("숫자/연도 변경 감지 (본문/표제 전체 대조)")

        # 2. 길이 보존 가드레일 (요약/누락 및 과도 확장 환각 방지)
        orig_body = (article.body_text or "").strip()
        ver_body = (report.verified_body_text or "").strip()
        if len(orig_body) >= 80:
            if len(ver_body) < len(orig_body) * 0.82:
                hard_reasons.append(
                    f"본문 길이 급감 감지(요약/생략 의심: {len(orig_body)}자 -> {len(ver_body)}자)"
                )
            orig_stripped = re.sub(r"\([가-힣\s]+\)", "", orig_body)
            ver_stripped = re.sub(r"\([가-힣\s]+\)", "", ver_body)
            if len(ver_stripped) > max(1, len(orig_stripped)) * 1.45:
                hard_reasons.append(
                    f"본문 과도 확장 감지(환각 의심: {len(orig_stripped)}자 -> {len(ver_stripped)}자)"
                )

        # 3. 판독불가 / 훼손 문자 잔존 검사 (Soft Flag: 교정본은 반영하되 재검수 플래그만 부착)
        combined_ver = f"{report.verified_headline or ''}\n{report.verified_body_text or ''}"
        if "[판독불가]" in combined_ver or "□" in combined_ver:
            soft_reasons.append("판독불가 문자 잔존(원본 이미지 재확인 필요)")

        all_reasons = hard_reasons + soft_reasons
        if hard_reasons:
            report.hard_block = True
        if all_reasons:
            report.needs_reinspection = True
            prefix = (report.reinspection_reason + "; ") if report.reinspection_reason else ""
            report.reinspection_reason = prefix + ", ".join(all_reasons)

        return report

    def _local_guard_hint(self) -> str:
        return _LOCAL_PATCH_GUARD_HINT if self.is_local else ""

    def _patch_system_prompt(self) -> str:
        default_patch = LOCAL_PATCH_SYSTEM_PROMPT if self.is_local else EXAONE_PATCH_SYSTEM_PROMPT
        return self._effective_system_prompt(default_override=default_patch)

    def _build_single_article_prompt(
        self,
        article: Article,
        page_context: str = "",
        reference_text: Optional[str] = None,
    ) -> str:
        ref_block = ""
        if reference_text and reference_text.strip():
            ref_block = (
                "\n[참고: PDF 원본 디지털 텍스트 레이어]\n"
                f"{reference_text.strip()[:4000]}\n"
            )

        if self._is_openai_compat():
            local_guard_hint = self._local_guard_hint()
            return f"""[검증 대상 기사]
- 기사 ID: {article.id}
- 지면 컨텍스트: {page_context}
- 카테고리: {article.category}

[헤드라인 원문]
{article.headline}

[부제 원문]
{article.subtitle or "(부제 없음)"}

[본문 원문]
{article.body_text}{ref_block}

위 기사에서 명백한 기계적 OCR 활자 오독·탈자·중복 오독만 찾아 패치 JSON으로 응답하십시오.
주의: 본문 재작성·한자 괄호 병기·옛 맞춤법/표준어/띄어쓰기 교정('잔듸', '-십시요', '-읍니다', '거치른', '굴르는', '히미한' 등) 및 숫자·연도·인명 수정을 절대 금지합니다.{local_guard_hint}{_EXAONE_PATCH_ARTICLE_SCHEMA_HINT}"""

        return f"""[검증 대상 기사 메타데이터]
- 기사 ID: {article.id}
- 지면 컨텍스트: {page_context}
- 카테고리: {article.category}

[헤드라인 원문]
{article.headline}

[부제 원문]
{article.subtitle or "(부제 없음)"}

[본문 원문]
{article.body_text}{ref_block}

위 기사의 OCR 텍스트에서 명백한 오탈자, 오독, 깨진 문자만 찾아 패치(corrections 스니펫) JSON(PatchArticleReport)으로 응답하십시오. (본문 전체 재출력 금지)
주의: 옛 맞춤법·표현, 숫자, 통계치, 인명은 임의로 수정하지 마시고 의심되는 경우 needs_reinspection을 true로 설정하십시오."""

    @staticmethod
    def _extract_gemini_usage(response: Any) -> Dict[str, int]:
        meta = getattr(response, "usage_metadata", None)
        if not meta:
            return {}
        prompt_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
        cand_tok = int(getattr(meta, "candidates_token_count", 0) or 0)
        thoughts_tok = int(getattr(meta, "thoughts_token_count", 0) or 0)
        billed_output = cand_tok + thoughts_tok
        total_tok = int(getattr(meta, "total_token_count", 0) or (prompt_tok + billed_output))
        usage_info: Dict[str, int] = {
            "prompt_tokens": prompt_tok,
            "output_tokens": billed_output,
            "total_tokens": total_tok,
        }
        if thoughts_tok:
            usage_info["thoughts_tokens"] = thoughts_tok
        return usage_info

    def verify_article(
        self,
        article: Article,
        page_context: str = "",
        reference_text: Optional[str] = None,
    ) -> ArticleVerificationReport:
        """단일 기사의 헤드라인, 부제, 본문을 검증하고 교정 보고서를 반환합니다."""
        if self.mock_mode:
            rep = self._mock_verify(article)
            return self._sanitize_report(rep, article)

        user_content = self._build_single_article_prompt(
            article, page_context=page_context, reference_text=reference_text
        )

        if self._is_openai_compat():
            sys_prompt = self._patch_system_prompt()
            raw_text, usage_info = self._call_exaone_sync(
                system_prompt=sys_prompt,
                user_content=user_content,
                max_tokens=16384,
            )
            return self._parse_article_report(raw_text, article, usage_info)

        sys_prompt = self._effective_system_prompt()

        client = self._ensure_client()
        config = self._build_gemini_verifier_config(
            system_instruction=sys_prompt,
            response_schema=PatchArticleReport,
            max_output_tokens=4096,
        )

        response = None
        delay = 2.0
        for attempt in range(1, 4):
            try:
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=[user_content],
                    config=config,
                )
                break
            except Exception as e:
                if attempt < 3 and is_transient_api_error(e):
                    logger.warning(
                        f"[AITextVerifier] 기사 검증 호출 일시적 오류({e}). {delay:.1f}초 후 재시도 ({attempt}/3)..."
                    )
                    time.sleep(delay)
                    delay *= 2.0
                else:
                    logger.error(f"[AITextVerifier] 기사 검증 실패: {e}")
                    raise

        usage_info = self._extract_gemini_usage(response)
        if usage_info:
            self.last_usage = usage_info

        return self._parse_article_report(response.text or "{}", article, usage_info)

    async def verify_article_async(
        self,
        article: Article,
        page_context: str = "",
        reference_text: Optional[str] = None,
    ) -> ArticleVerificationReport:
        """비동기 방식으로 단일 기사를 검증합니다."""
        if self.mock_mode:
            await asyncio.sleep(0.1)
            self.last_usage = {"prompt_tokens": 400, "output_tokens": 150, "total_tokens": 550}
            rep = self._mock_verify(article)
            return self._sanitize_report(rep, article)

        user_content = self._build_single_article_prompt(
            article, page_context=page_context, reference_text=reference_text
        )

        if self._is_openai_compat():
            sys_prompt = self._patch_system_prompt()
            raw_text, usage_info = await self._call_exaone_async(
                system_prompt=sys_prompt,
                user_content=user_content,
                max_tokens=16384,
            )
            return self._parse_article_report(raw_text, article, usage_info)

        sys_prompt = self._effective_system_prompt()

        client = self._ensure_client()
        config = self._build_gemini_verifier_config(
            system_instruction=sys_prompt,
            response_schema=PatchArticleReport,
            max_output_tokens=4096,
        )

        response = None
        delay = 2.0
        for attempt in range(1, 4):
            try:
                response = await client.aio.models.generate_content(
                    model=self.model_name,
                    contents=[user_content],
                    config=config,
                )
                break
            except Exception as e:
                if attempt < 3 and is_transient_api_error(e):
                    logger.warning(
                        f"[AITextVerifier] 기사 비동기 검증 일시적 오류({e}). {delay:.1f}초 후 재시도 ({attempt}/3)..."
                    )
                    await asyncio.sleep(delay)
                    delay *= 2.0
                else:
                    logger.error(f"[AITextVerifier] 기사 비동기 검증 실패: {e}")
                    raise

        usage_info = self._extract_gemini_usage(response)
        if usage_info:
            self.last_usage = usage_info

        return self._parse_article_report(response.text or "{}", article, usage_info)

    @staticmethod
    def _fallback_keep_original_report(article: Article, reason: str) -> ArticleVerificationReport:
        return ArticleVerificationReport(
            article_id=article.id,
            original_headline=article.headline,
            verified_headline=article.headline,
            original_subtitle=article.subtitle,
            verified_subtitle=article.subtitle,
            original_body_text=article.body_text,
            verified_body_text=article.body_text,
            has_corrections=False,
            corrections_count=0,
            corrections=[],
            confidence_score=0.75,
            needs_reinspection=True,
            hard_block=False,
            reinspection_reason=f"2차 교열 건너뜀(원문 유지): {reason}",
            review_notes=reason,
        )

    @staticmethod
    def _apply_safe_updates(
        articles: List[Article],
        reports: List[ArticleVerificationReport],
    ) -> Tuple[List[Article], int, int]:
        report_by_id = {r.article_id: r for r in reports}
        article_ids = {a.id for a in articles}
        single_unmatched_fallback = (
            len(articles) == 1
            and len(reports) == 1
            and reports[0].article_id not in article_ids
        )
        updated_articles: List[Article] = []
        corrected_articles_count = 0
        total_corrections = 0

        for idx, art in enumerate(articles):
            rep = report_by_id.get(art.id)
            if rep is None and single_unmatched_fallback:
                rep = reports[0]
            if rep is None:
                updated_articles.append(art)
                continue

            text_changed = (
                bool(rep.verified_headline and rep.verified_headline != art.headline)
                or bool(rep.verified_body_text and rep.verified_body_text != art.body_text)
                or bool(rep.verified_subtitle and rep.verified_subtitle != art.subtitle)
            )
            # Hard Block(숫자 변조/길이 급감·과도확장) 또는 모델 저신뢰(<0.8) 시 원문 보존
            # Soft Flag([판독불가] 잔존만 있는 경우)는 안전한 활자 교정/한자 병기를 반영하고 검수 플래그만 유지
            can_apply = (not rep.hard_block) and (rep.confidence_score >= 0.8)

            if (rep.has_corrections or text_changed) and can_apply:
                corrected_articles_count += 1
                total_corrections += max(rep.corrections_count, 1 if text_changed else 0)
                updated_articles.append(
                    art.model_copy(
                        update={
                            "headline": rep.verified_headline or art.headline,
                            "subtitle": rep.verified_subtitle if rep.verified_subtitle else art.subtitle,
                            "body_text": rep.verified_body_text or art.body_text,
                        }
                    )
                )
            else:
                updated_articles.append(art)

        return updated_articles, corrected_articles_count, total_corrections

    @staticmethod
    def _build_page_context(page_result: PageLayoutResult) -> str:
        iss_raw = (page_result.issue_number or "").strip()
        iss_label = iss_raw if (not iss_raw or iss_raw.startswith("제")) else f"제{iss_raw}"
        base = (
            f"{page_result.masthead or ''} {page_result.issue_date or ''} "
            f"{iss_label} {page_result.page_num or 1}면"
        ).strip()
        headlines = [a.headline.strip() for a in page_result.articles[:8] if a.headline and a.headline.strip()]
        if headlines:
            return f"{base} | 지면 주요 기사: {' / '.join(headlines)}"
        return base

    def verify_page_articles(
        self,
        page_result: PageLayoutResult,
        reference_texts: Optional[Dict[str, str]] = None,
    ) -> Tuple[PageLayoutResult, PageVerificationSummary]:
        """
        한 지면 내의 모든 기사를 순차 검증하여 교정된 PageLayoutResult와 검증 요약을 반환합니다.
        (안전 규칙: 명백한 활자 오독만 자동 적용, 숫자 변경이나 재점검 필요 건은 원문 보존 후 검수 플래그)
        """
        page_context = self._build_page_context(page_result)
        reports: List[ArticleVerificationReport] = []
        ref_map = reference_texts or {}

        for art in page_result.articles:
            rep = self.verify_article(
                art, page_context=page_context, reference_text=ref_map.get(art.id)
            )
            reports.append(rep)

        updated_articles, corrected_articles_count, total_corrections = self._apply_safe_updates(
            page_result.articles, reports
        )

        tot_p = sum(r.usage.get("prompt_tokens", 0) for r in reports)
        tot_o = sum(r.usage.get("output_tokens", 0) for r in reports)
        tot_t = sum(r.usage.get("total_tokens", 0) for r in reports)
        page_usage = {"prompt_tokens": tot_p, "output_tokens": tot_o, "total_tokens": tot_t}
        self.last_usage = page_usage

        updated_page_result = page_result.model_copy(update={"articles": updated_articles})
        summary = PageVerificationSummary(
            page_id=f"{page_result.issue_date}_p{page_result.page_num}",
            total_articles=len(page_result.articles),
            corrected_articles_count=corrected_articles_count,
            total_corrections=total_corrections,
            articles_reports=reports,
            total_usage=page_usage,
        )
        return updated_page_result, summary

    async def verify_page_articles_async(
        self,
        page_result: PageLayoutResult,
        max_concurrency: int = 3,
        reference_texts: Optional[Dict[str, str]] = None,
        suppress_article_errors: bool = False,
    ) -> Tuple[PageLayoutResult, PageVerificationSummary]:
        """지면 내의 모든 기사를 비동기 병렬로 검증합니다."""
        page_context = self._build_page_context(page_result)
        sem = asyncio.Semaphore(max_concurrency)
        ref_map = reference_texts or {}

        async def _run_single(art: Article) -> ArticleVerificationReport:
            async with sem:
                try:
                    return await self.verify_article_async(
                        art, page_context=page_context, reference_text=ref_map.get(art.id)
                    )
                except Exception as err:
                    if not suppress_article_errors or _is_permanent_verifier_error(err):
                        raise
                    logger.warning(
                        f"[AITextVerifier] 기사 '{art.id}' 개별 교열 실패(원문 유지): {_format_exc(err)}"
                    )
                    return self._fallback_keep_original_report(art, _format_exc(err))

        tasks = [_run_single(art) for art in page_result.articles]
        reports: List[ArticleVerificationReport] = await asyncio.gather(*tasks)

        updated_articles, corrected_articles_count, total_corrections = self._apply_safe_updates(
            page_result.articles, reports
        )

        tot_p = sum(r.usage.get("prompt_tokens", 0) for r in reports)
        tot_o = sum(r.usage.get("output_tokens", 0) for r in reports)
        tot_t = sum(r.usage.get("total_tokens", 0) for r in reports)
        page_usage = {"prompt_tokens": tot_p, "output_tokens": tot_o, "total_tokens": tot_t}
        self.last_usage = page_usage

        updated_page_result = page_result.model_copy(update={"articles": updated_articles})
        summary = PageVerificationSummary(
            page_id=f"{page_result.issue_date}_p{page_result.page_num}",
            total_articles=len(page_result.articles),
            corrected_articles_count=corrected_articles_count,
            total_corrections=total_corrections,
            articles_reports=reports,
            total_usage=page_usage,
        )
        return updated_page_result, summary

    @staticmethod
    def _chunk_articles(
        articles: List[Article],
        max_articles: int = 5,
        max_chars: int = 5000,
    ) -> List[List[Article]]:
        """대용량 지면에서 출력 토큰 절단 및 추론 타임아웃을 방지하기 위해 적정 크기의 청크로 분할합니다."""
        total_chars = sum(len(a.headline or "") + len(a.body_text or "") for a in articles)
        if len(articles) <= max_articles and total_chars <= max_chars:
            return [articles]

        chunks: List[List[Article]] = []
        current_chunk: List[Article] = []
        current_chars = 0

        for art in articles:
            art_len = len(art.headline or "") + len(art.body_text or "")
            if current_chunk and (len(current_chunk) >= max_articles or (current_chars + art_len) > max_chars):
                chunks.append(current_chunk)
                current_chunk = []
                current_chars = 0
            current_chunk.append(art)
            current_chars += art_len

        if current_chunk:
            chunks.append(current_chunk)
        return chunks

    async def _verify_chunk_batch_async(
        self,
        chunk: List[Article],
        page_id: str,
        page_context: str,
        ref_map: Dict[str, str],
        captions_payload: Optional[List[Dict[str, Any]]] = None,
        caption_entries_out: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Tuple[List[ArticleVerificationReport], Dict[str, int]]:
        articles_payload = []
        for a in chunk:
            entry: Dict[str, Any] = {
                "article_id": a.id,
                "headline": a.headline,
                "subtitle": a.subtitle or "",
                "category": a.category or "일반",
                "body_text": a.body_text,
            }
            if a.id in ref_map and ref_map[a.id].strip():
                entry["pdf_digital_reference_text"] = ref_map[a.id].strip()[:2500]
            articles_payload.append(entry)

        if self._is_openai_compat():
            local_guard_hint = self._local_guard_hint()
            cap_section = ""
            if captions_payload:
                cap_section = (
                    f"\n\n[사진·도표 캡션 목록 (결과 JSON의 captions 배열에 교정 패치 함께 반환)]\n"
                    f"{json.dumps(captions_payload, ensure_ascii=False, indent=2)}"
                )
            user_content = f"""[검증 대상 지면 컨텍스트]
{page_context}
총 기사 수: {len(chunk)}개

[지면 내 기사 목록]
{json.dumps(articles_payload, ensure_ascii=False, indent=2)}{cap_section}

위 각 기사의 OCR 텍스트에서 명백한 기계적 활자 오독·탈자·중복 오독만 찾아 패치 JSON 보고서로 일괄 응답하십시오.
주의: 본문 재작성·옛 맞춤법/표준어/띄어쓰기 교정('잔듸', '-십시요', '-읍니다', '거치른', '굴르는', '히미한' 등) 및 숫자·연도·인명 수정을 절대 금지합니다.{local_guard_hint}{_EXAONE_PATCH_BATCH_SCHEMA_HINT}"""

            sys_prompt = self._patch_system_prompt()
            raw_text, usage_info = await self._call_exaone_async(
                system_prompt=sys_prompt,
                user_content=user_content,
                max_tokens=24576,
            )
            cleaned_json = self._clean_json_text(raw_text or "{}")
            parsed = json.loads(cleaned_json)
            if caption_entries_out is not None and isinstance(parsed, dict):
                raw_caps = parsed.get("captions")
                if isinstance(raw_caps, list):
                    for ce in raw_caps:
                        if isinstance(ce, dict) and ce.get("asset_id"):
                            caption_entries_out[str(ce["asset_id"])] = ce
            raw_reports = (
                parsed.get("articles_reports")
                or parsed.get("articles")
                or parsed.get("reports")
                or []
            )
            art_by_id = {a.id: a for a in chunk}
            reports: List[ArticleVerificationReport] = []
            any_matched_id = any(
                isinstance(rd, dict) and str(rd.get("article_id") or "").strip() in art_by_id
                for rd in raw_reports
            )
            for r_dict in raw_reports:
                if not isinstance(r_dict, dict):
                    continue
                rid = str(r_dict.get("article_id") or "").strip()
                target_art = art_by_id.get(rid)
                if target_art is None:
                    if len(chunk) == 1 and not any_matched_id:
                        target_art = chunk[0]
                    else:
                        logger.warning(f"[AITextVerifier/EXAONE] 알 수 없는 article_id={rid!r} 응답 제외 (교차 오염 방지)")
                        continue
                rep = ArticleVerificationReport.model_validate(
                    self._normalize_report_dict(r_dict, target_art)
                )
                rep = self._normalize_report_texts(rep)
                reports.append(self._sanitize_report(rep, target_art))
            return reports, usage_info

        cap_section_gem = ""
        if captions_payload:
            cap_section_gem = (
                f"\n\n[사진·도표 캡션 목록 (captions 필드에 asset_id별 패치 함께 응답, 기호 ◀▶▲▼ 유지)]\n"
                f"{json.dumps(captions_payload, ensure_ascii=False, indent=2)}"
            )
        user_content = f"""[검증 대상 지면 컨텍스트]
{page_context}
총 기사 수: {len(chunk)}개

[지면 내 기사 목록]
{json.dumps(articles_payload, ensure_ascii=False, indent=2)}{cap_section_gem}

위 지면의 각 기사 OCR 텍스트에서 명백한 오탈자, 오독, 깨진 문자만 찾아 패치(corrections 스니펫) JSON(PatchPageSummary)으로 일괄 응답하십시오. (원문/본문 전체 재출력 금지)
주의: 옛 맞춤법·표현, 숫자, 통계치, 인명은 임의로 수정하지 마시고 의심되는 경우 needs_reinspection을 true로 설정하십시오."""

        sys_prompt = self._effective_system_prompt()

        client = self._ensure_client()
        config = self._build_gemini_verifier_config(
            system_instruction=sys_prompt,
            response_schema=PatchPageSummary,
            max_output_tokens=8192,
        )

        response = None
        delay = 2.0
        for attempt in range(1, 4):
            try:
                response = await client.aio.models.generate_content(
                    model=self.model_name,
                    contents=[user_content],
                    config=config,
                )
                break
            except Exception as e:
                if attempt < 3 and is_transient_api_error(e):
                    logger.warning(f"[AITextVerifier] 지면 일괄 교열 일시적 오류({e}). {delay:.1f}초 후 재시도...")
                    await asyncio.sleep(delay)
                    delay *= 2.0
                else:
                    raise

        usage_info = self._extract_gemini_usage(response)

        cleaned_json = self._clean_json_text(response.text or "{}")
        parsed = json.loads(cleaned_json)
        if caption_entries_out is not None and isinstance(parsed, dict):
            raw_caps = parsed.get("captions")
            if isinstance(raw_caps, list):
                for ce in raw_caps:
                    if isinstance(ce, dict) and ce.get("asset_id"):
                        caption_entries_out[str(ce["asset_id"])] = ce

        raw_reports = (
            parsed.get("articles_reports")
            or parsed.get("articles")
            or parsed.get("reports")
            or []
        ) if isinstance(parsed, dict) else []
        art_by_id = {a.id: a for a in chunk}
        any_matched_id = any(
            isinstance(rd, dict) and str(rd.get("article_id") or "").strip() in art_by_id
            for rd in raw_reports
        )
        sanitized_reports: List[ArticleVerificationReport] = []
        for r_dict in raw_reports:
            if not isinstance(r_dict, dict):
                continue
            rid = str(r_dict.get("article_id") or "").strip()
            target_art = art_by_id.get(rid)
            if target_art is None:
                if len(chunk) == 1 and not any_matched_id:
                    target_art = chunk[0]
                else:
                    logger.warning(f"[AITextVerifier/Gemini] 알 수 없는 article_id={rid!r} 응답 제외 (교차 오염 방지)")
                    continue
            if r_dict.get("verified_body_text"):
                rep = ArticleVerificationReport.model_validate(r_dict)
            else:
                rep = ArticleVerificationReport.model_validate(
                    self._normalize_report_dict(r_dict, target_art)
                )
            sanitized_reports.append(
                self._sanitize_report(self._normalize_report_texts(rep), target_art)
            )
        return sanitized_reports, usage_info

    async def verify_page_articles_batch_async(
        self,
        page_result: PageLayoutResult,
        reference_texts: Optional[Dict[str, str]] = None,
        log_callback: Optional[Callable[[str], None]] = None,
        page_deadline_sec: Optional[float] = None,
        include_captions: bool = False,
    ) -> Tuple[PageLayoutResult, PageVerificationSummary]:
        """
        [고속·저비용 최적화] 지면 내의 기사를 일괄(대용량 시 자동 청크 분할) 교열합니다.
        - K-EXAONE 2.5 등 추론 모델은 단일 웨이브(최대 4건/3,600자) 패치 청크로 분할 후 시차 병렬 스트리밍 처리.
        - 인증 오류 등 영구 오류는 즉시 중단하고, 부분 시간 초과 시 완료된 청크 결과를 최대한 보존합니다.
        """
        page_id = f"{page_result.issue_date}_p{page_result.page_num}"
        if not page_result.articles:
            empty_summary = PageVerificationSummary(
                page_id=page_id,
                total_articles=0,
                corrected_articles_count=0,
                total_corrections=0,
                articles_reports=[],
                total_usage={},
            )
            return page_result, empty_summary

        if self.mock_mode:
            return await self.verify_page_articles_async(page_result, reference_texts=reference_texts)

        page_context = self._build_page_context(page_result)
        ref_map = reference_texts or {}

        # K-EXAONE 2.5는 필수 추론 모델이므로 소형 청크(최대 3건/2,600자) 패치로 타임아웃 위험 최소화
        if self.provider == "exaone":
            chunks = self._chunk_articles(page_result.articles, max_articles=3, max_chars=2600)
        else:
            chunks = self._chunk_articles(page_result.articles, max_articles=5, max_chars=5000)

        n_chunks = len(chunks)
        gemini_chunk_sem = asyncio.Semaphore(3) if self.provider != "exaone" else None

        integrated_captions_payload: Optional[List[Dict[str, Any]]] = None
        integrated_caption_entries: Dict[str, Dict[str, Any]] = {}
        if include_captions and self.provider == "gemini":
            cap_targets = [
                va for va in (page_result.visual_assets or []) if (va.caption or "").strip()
            ]
            if cap_targets:
                integrated_captions_payload = [
                    {
                        "asset_id": va.id,
                        "asset_type": va.asset_type,
                        "caption": (va.caption or "").strip(),
                    }
                    for va in cap_targets
                ]

        async def _process_one_chunk(
            c_idx: int, chunk: List[Article]
        ) -> Tuple[int, List[ArticleVerificationReport], Dict[str, int]]:
            t0 = time.monotonic()
            chunk_usage = {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}
            chunk_kw: Dict[str, Any] = {}
            if integrated_captions_payload and c_idx == n_chunks:
                chunk_kw["captions_payload"] = integrated_captions_payload
                chunk_kw["caption_entries_out"] = integrated_caption_entries
            try:
                if gemini_chunk_sem is not None:
                    async with gemini_chunk_sem:
                        c_reports, c_usage = await self._verify_chunk_batch_async(
                            chunk=chunk,
                            page_id=page_id,
                            page_context=page_context,
                            ref_map=ref_map,
                            **chunk_kw,
                        )
                else:
                    c_reports, c_usage = await self._verify_chunk_batch_async(
                        chunk=chunk,
                        page_id=page_id,
                        page_context=page_context,
                        ref_map=ref_map,
                        **chunk_kw,
                    )
                for k in ("prompt_tokens", "output_tokens", "total_tokens"):
                    chunk_usage[k] += int(c_usage.get(k, 0) or 0)

                returned_ids = {r.article_id for r in c_reports}
                missing = [a for a in chunk if a.id not in returned_ids]
                for ma in missing:
                    try:
                        m_rep = await self.verify_article_async(
                            ma, page_context=page_context, reference_text=ref_map.get(ma.id)
                        )
                        c_reports.append(m_rep)
                        for k in ("prompt_tokens", "output_tokens", "total_tokens"):
                            chunk_usage[k] += int((m_rep.usage or {}).get(k, 0) or 0)
                    except Exception as m_err:
                        if _is_permanent_verifier_error(m_err):
                            raise
                        c_reports.append(self._fallback_keep_original_report(ma, _format_exc(m_err)))

                if log_callback:
                    elapsed = time.monotonic() - t0
                    log_callback(
                        f"2차 교열 청크 {c_idx}/{n_chunks} 완료 ({len(chunk)}건, {elapsed:.1f}s)"
                    )
                return c_idx, c_reports, chunk_usage
            except Exception as chunk_err:
                if _is_permanent_verifier_error(chunk_err):
                    raise
                err_desc = _format_exc(chunk_err)
                # 타임아웃 오류는 이미 API 지연 상태이므로 연쇄 개별 폴백 호출을 막고 원문을 즉시 보존
                if isinstance(chunk_err, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException)):
                    logger.warning(
                        f"[AITextVerifier] 청크 {c_idx}/{n_chunks} 시간 초과({err_desc}) -> 연쇄 폴백 생략 및 원문 유지"
                    )
                    if log_callback:
                        log_callback(
                            f"2차 교열 청크 {c_idx}/{n_chunks} 시간 초과({err_desc}) -> 해당 {len(chunk)}건 원문 유지"
                        )
                    return c_idx, [self._fallback_keep_original_report(a, err_desc) for a in chunk], chunk_usage

                logger.warning(
                    f"[AITextVerifier] 청크 {c_idx}/{n_chunks} 일괄 교열 실패({err_desc}) -> 해당 청크({len(chunk)}건) 개별 교열 폴백"
                )
                if log_callback:
                    log_callback(
                        f"2차 교열 청크 {c_idx}/{n_chunks} 일괄 실패({err_desc}) -> 개별 기사 폴백 중..."
                    )
                if len(chunk) == 1:
                    return c_idx, [self._fallback_keep_original_report(chunk[0], err_desc)], chunk_usage
                sub_page = page_result.model_copy(update={"articles": chunk})
                _, sub_sum = await self.verify_page_articles_async(
                    sub_page,
                    max_concurrency=2 if self.provider == "exaone" else 3,
                    reference_texts=ref_map,
                    suppress_article_errors=True,
                )
                for k in ("prompt_tokens", "output_tokens", "total_tokens"):
                    chunk_usage[k] += int(sub_sum.total_usage.get(k, 0) or 0)
                return c_idx, sub_sum.articles_reports, chunk_usage

        chunk_results: List[Tuple[int, List[ArticleVerificationReport], Dict[str, int]]] = []
        if n_chunks > 1 or page_deadline_sec is not None:
            task_to_chunk: Dict[asyncio.Task[Any], Tuple[int, List[Article]]] = {
                asyncio.create_task(_process_one_chunk(c_idx, chunk)): (c_idx, chunk)
                for c_idx, chunk in enumerate(chunks, start=1)
            }
            pending = set(task_to_chunk.keys())
            deadline_ts = (time.monotonic() + float(page_deadline_sec)) if page_deadline_sec else None

            while pending:
                wait_to: Optional[float] = None
                if deadline_ts is not None:
                    wait_to = max(0.0, deadline_ts - time.monotonic())
                    if wait_to <= 0.0:
                        break
                done, pending = await asyncio.wait(
                    pending,
                    timeout=wait_to,
                    return_when=asyncio.FIRST_EXCEPTION,
                )
                if not done and deadline_ts is not None and time.monotonic() >= deadline_ts:
                    break
                for task_done in done:
                    exc = task_done.exception()
                    if exc is not None:
                        for p in pending:
                            p.cancel()
                        if pending:
                            await asyncio.gather(*pending, return_exceptions=True)
                        raise exc
                    chunk_results.append(task_done.result())

            if pending:
                for p in pending:
                    p.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for p in pending:
                    c_idx, chunk = task_to_chunk[p]
                    fallback_reps = [
                        self._fallback_keep_original_report(art, "청크 교열 시간 초과(원문 유지)")
                        for art in chunk
                    ]
                    chunk_results.append((c_idx, fallback_reps, {}))
                    if log_callback:
                        log_callback(
                            f"2차 교열 청크 {c_idx}/{n_chunks} 시간 초과 -> 해당 {len(chunk)}건 원문 유지"
                        )
            chunk_results.sort(key=lambda item: item[0])
        else:
            for c_idx, chunk in enumerate(chunks, start=1):
                chunk_results.append(await _process_one_chunk(c_idx, chunk))

        all_reports: List[ArticleVerificationReport] = []
        tot_usage = {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        for _, c_reps, c_use in chunk_results:
            all_reports.extend(c_reps)
            for k in ("prompt_tokens", "output_tokens", "total_tokens"):
                tot_usage[k] += int(c_use.get(k, 0) or 0)

        self.last_usage = tot_usage
        updated_articles, corrected_cnt, total_corrs = self._apply_safe_updates(
            page_result.articles, all_reports
        )
        summary = PageVerificationSummary(
            page_id=page_id,
            total_articles=len(page_result.articles),
            corrected_articles_count=corrected_cnt,
            total_corrections=total_corrs,
            articles_reports=all_reports,
            total_usage=tot_usage,
            captions_applied=bool(integrated_captions_payload),
        )
        updated_page_result = page_result.model_copy(update={"articles": updated_articles})
        if integrated_caption_entries:
            updated_page_result, _ = self._apply_caption_entries_to_page(
                updated_page_result, integrated_caption_entries, log_callback=log_callback
            )
        return updated_page_result, summary

    async def verify_page_captions_async(
        self,
        page_result: PageLayoutResult,
        log_callback: Optional[Callable[[str], None]] = None,
    ) -> Tuple[PageLayoutResult, Dict[str, Any]]:
        """
        지면 내 사진·도표 캡션(`visual_assets[].caption`)을 일괄 교열합니다.
        옛 표기/맞춤법 현대화, 숫자·연도 변경, 캡션 방향/기호(`◀▶▲▼●○◆`) 훼손을 차단하며,
        영구 오류(`LocalLLMUnavailableError`, 인증 오류 등) 외의 실패 시 원문 캡션을 보존합니다.
        """
        stats: Dict[str, Any] = {
            "checked": 0,
            "corrected": 0,
            "corrections": 0,
            "prompt_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
        }
        visuals = list(page_result.visual_assets or [])
        targets = [(idx, va) for idx, va in enumerate(visuals) if (va.caption or "").strip()]
        if not targets:
            return page_result, stats

        stats["checked"] = len(targets)

        sys_prompt = (
            "당신은 한국 대학신문(안동대신문/안동학보) 아카이브의 사진·도표 캡션 전문 교열자입니다.\n"
            "반드시 지켜야 할 원칙:\n"
            "1. OCR 글자 오독(모양 유사 오타) 및 명백한 띄어쓰기 결합 오류만 최소 패치로 교정하십시오.\n"
            "2. 원문의 옛 표기/맞춤법(예: 하야, 되여, 십시요, 읍니다, 촛점 등), 한자 표기, 문체는 현대화하지 마십시오.\n"
            "3. 숫자·연도·인명·기관명 및 캡션 기호(◀, ▶, ▲, ▼, ●, ○, ◆, ◇, ※ 등)는 절대 변경·삭제하지 마십시오.\n"
            "4. 원문이 정확하거나 판단이 불확실하면 corrections를 빈 배열([])로 두십시오.\n"
            "5. 반드시 순수 JSON 객체만 출력하십시오.\n"
            "출력 JSON 스키마:\n"
            '{"captions": [{"asset_id": "img_01", "corrections": [{"original_snippet": "원문구절", '
            '"corrected_snippet": "교정구절", "reason": "사유", "confidence": 0.95}], "corrected_caption": null}]}'
        )
        items_payload = [
            {
                "asset_id": va.id,
                "asset_type": va.asset_type,
                "context_text": (va.context_text or "").strip(),
                "caption": (va.caption or "").strip(),
            }
            for _, va in targets
        ]
        headlines_ctx = [
            {"id": a.id, "headline": a.headline}
            for a in (page_result.articles or [])[:12]
        ]
        user_content = json.dumps(
            {
                "issue_date": page_result.issue_date,
                "page_num": page_result.page_num,
                "page_headlines": headlines_ctx,
                "captions": items_payload,
            },
            ensure_ascii=False,
        )

        usage_info: Dict[str, int] = {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        try:
            if self._is_openai_compat():
                raw_text, usage_info = await self._call_exaone_async(
                    system_prompt=sys_prompt,
                    user_content=user_content,
                    max_tokens=4096,
                )
            else:
                client = self._ensure_client()
                config = self._build_gemini_verifier_config(
                    system_instruction=sys_prompt,
                    max_output_tokens=4096,
                )
                response = None
                delay = 2.0
                for attempt in range(1, 4):
                    try:
                        response = await client.aio.models.generate_content(
                            model=self.model_name,
                            contents=[user_content],
                            config=config,
                        )
                        break
                    except Exception as e:
                        if attempt < 3 and is_transient_api_error(e):
                            await asyncio.sleep(delay)
                            delay *= 2.0
                        else:
                            raise
                usage_info = self._extract_gemini_usage(response)
                raw_text = (getattr(response, "text", None) or "{}")

            parsed = json.loads(self._clean_json_text(raw_text))
        except Exception as exc:
            if _is_permanent_verifier_error(exc):
                raise
            err_desc = _format_exc(exc)
            logger.warning(f"[AITextVerifier] 캡션 일괄 교열 실패(원본 캡션 유지): {err_desc}")
            if log_callback:
                log_callback(f"캡션 교열 실패(원본 유지): {err_desc}")
            stats["error"] = err_desc
            return page_result, stats

        for k in ("prompt_tokens", "output_tokens", "total_tokens"):
            stats[k] = int(usage_info.get(k, 0) or 0)

        caption_entries: Dict[str, Dict[str, Any]] = {}
        raw_list = parsed.get("captions") if isinstance(parsed, dict) else parsed
        if isinstance(raw_list, list):
            for entry in raw_list:
                if isinstance(entry, dict) and entry.get("asset_id"):
                    caption_entries[str(entry["asset_id"])] = entry
        elif isinstance(raw_list, dict):
            for k_id, entry in raw_list.items():
                if isinstance(entry, dict):
                    caption_entries[str(k_id)] = entry

        updated_page, cap_stats = self._apply_caption_entries_to_page(
            page_result, caption_entries, log_callback=log_callback
        )
        stats["corrected"] = cap_stats["corrected"]
        stats["corrections"] = cap_stats["corrections"]
        return updated_page, stats

    def _apply_caption_entries_to_page(
        self,
        page_result: PageLayoutResult,
        caption_entries: Dict[str, Dict[str, Any]],
        log_callback: Optional[Callable[[str], None]] = None,
    ) -> Tuple[PageLayoutResult, Dict[str, int]]:
        visuals = list(page_result.visual_assets or [])
        targets = [(idx, va) for idx, va in enumerate(visuals) if (va.caption or "").strip()]
        marker_chars = ("◀", "▶", "▲", "▼", "●", "○", "◆", "◇", "※", "★", "☆")
        corrected_cnt = 0
        corrections_cnt = 0
        updated_visuals = list(visuals)

        for idx, va in targets:
            entry = caption_entries.get(va.id)
            if not entry:
                continue
            orig_caption = (va.caption or "").strip()
            candidate = orig_caption
            applied_here = 0

            raw_corrs = entry.get("corrections") or []
            if isinstance(raw_corrs, list):
                for item in raw_corrs:
                    if not isinstance(item, dict):
                        continue
                    orig = str(item.get("original_snippet") or "").strip()
                    corr = str(item.get("corrected_snippet") or "").strip()
                    reason = str(item.get("reason") or "")
                    if not orig or orig == corr:
                        continue
                    conf_raw = item.get("confidence")
                    if self.is_local and conf_raw is not None:
                        try:
                            if float(conf_raw) < _LOCAL_MIN_CORRECTION_CONFIDENCE:
                                continue
                        except (TypeError, ValueError):
                            pass
                    if re.findall(r"\d+", orig) != re.findall(r"\d+", corr):
                        continue
                    if any(orig.count(sym) != corr.count(sym) for sym in marker_chars):
                        continue
                    if self._is_disallowed_orthography_change(orig, corr, reason):
                        continue
                    new_cap, ok = self._apply_patch_to_span(candidate, orig, corr)
                    if ok:
                        candidate = new_cap
                        applied_here += 1

            # corrections 패치가 없을 때만 corrected_caption 직접 대체 검토 (엄격 가드레일)
            if applied_here == 0 and entry.get("corrected_caption"):
                full_cand = str(entry["corrected_caption"]).strip()
                if (
                    full_cand
                    and full_cand != orig_caption
                    and re.findall(r"\d+", orig_caption) == re.findall(r"\d+", full_cand)
                    and all(orig_caption.count(sym) == full_cand.count(sym) for sym in marker_chars)
                    and len(full_cand) >= max(2, int(len(orig_caption) * 0.8))
                    and len(full_cand) <= max(len(orig_caption) + 8, int(len(orig_caption) * 1.35))
                    and not self._is_disallowed_orthography_change(orig_caption, full_cand, "캡션 교정")
                ):
                    candidate = full_cand
                    applied_here = 1

            if (
                applied_here > 0
                and candidate.strip()
                and candidate.strip() != orig_caption
                and re.findall(r"\d+", orig_caption) == re.findall(r"\d+", candidate)
            ):
                updated_visuals[idx] = va.model_copy(update={"caption": candidate.strip()})
                corrected_cnt += 1
                corrections_cnt += applied_here

        if log_callback and corrected_cnt > 0:
            log_callback(f"캡션 교열 완료: {corrected_cnt}/{len(targets)}건 보정 ({corrections_cnt}곳)")

        out_stats = {"corrected": corrected_cnt, "corrections": corrections_cnt}
        if corrected_cnt == 0:
            return page_result, out_stats
        return page_result.model_copy(update={"visual_assets": updated_visuals}), out_stats
