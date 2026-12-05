"""v2 DP=2/TP=2 vLLM 엔드포인트 비동기 로드밸런서 및 Guided JSON 클라이언트 풀."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import random
import re
import threading
import time
import types
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple, Type, Union, get_args, get_origin

import httpx
from PIL import Image
from pydantic import BaseModel

from gp_newspaper_ocr.v2.vllm_controller import _endpoint_root, _normalize_v1_endpoint

logger = logging.getLogger(__name__)

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```\s*$", flags=re.DOTALL | re.IGNORECASE)
_TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}
_FAILOVER_EXCEPTIONS = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadTimeout,
    httpx.WriteTimeout,
    httpx.PoolTimeout,
    httpx.TransportError,
)
_HEALTH_COOLDOWN_SEC = 15.0


@dataclass
class _EndpointState:
    url: str
    in_flight: int = 0
    healthy: bool = True
    consecutive_failures: int = 0
    last_error_ts: float = 0.0
    total_requests: int = 0


def _strip_think_blocks(text: str) -> str:
    """추론 모델의 <think>...</think> 및 미완결 <think> 블록을 제거합니다."""
    cleaned = _THINK_TAG_RE.sub("", text or "")
    m_open = re.search(r"<think>", cleaned, flags=re.IGNORECASE)
    if m_open:
        tail = cleaned[m_open.end() :]
        brace_idx = tail.find("{")
        if brace_idx != -1:
            cleaned = cleaned[: m_open.start()] + tail[brace_idx:]
        else:
            cleaned = cleaned[: m_open.start()]
    return cleaned.strip()


def _strip_json_fences(text: str) -> str:
    """응답 JSON을 감싸는 마크다운 코드펜스(```json ... ```)를 제거합니다."""
    stripped = text.strip()
    m = _CODE_FENCE_RE.match(stripped)
    if m:
        return m.group(1).strip()
    return stripped


def _encode_pil_image_jpeg_b64(image: Image.Image, quality: int = 90) -> str:
    """PIL Image를 RGB JPEG Base64 문자열로 인코딩합니다."""
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    try:
        with io.BytesIO() as buf:
            rgb.save(buf, format="JPEG", quality=quality)
            return base64.b64encode(buf.getvalue()).decode("ascii")
    finally:
        if rgb is not image:
            rgb.close()


def _schema_hint_text(response_schema: Optional[Type[BaseModel]]) -> str:
    if response_schema is None or not hasattr(response_schema, "model_json_schema"):
        return ""
    schema_json = json.dumps(response_schema.model_json_schema(), ensure_ascii=False)
    return (
        "\n\n[필수 JSON 출력 스키마]\n"
        "마크다운 코드펜스나 부가 설명 없이 아래 JSON Schema를 준수하는 단일 JSON 객체만 출력하십시오:\n"
        f"{schema_json}"
    )


def _extract_chat_text_and_usage(
    data: Dict[str, Any],
    expect_json: bool = False,
) -> Tuple[str, Dict[str, int]]:
    """OpenAI 호환 Chat Completions 응답 JSON에서 본문과 토큰 사용량을 추출합니다."""
    choices = data.get("choices") or []
    if not choices:
        err = data.get("error")
        if err:
            raise ValueError(f"vLLM API error response: {err}")
        raise ValueError(f"vLLM response missing choices: {data}")

    message = (choices[0] or {}).get("message") or {}
    raw_content = message.get("content")
    if isinstance(raw_content, str):
        text = raw_content
    elif isinstance(raw_content, list):
        parts: List[str] = []
        for item in raw_content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") in ("text", "output_text"):
                parts.append(str(item.get("text") or ""))
        text = "".join(parts)
    else:
        text = ""

    content = _strip_think_blocks(text)
    if expect_json:
        content = _strip_json_fences(content)

    if not content:
        reasoning_raw = str(message.get("reasoning_content") or message.get("reasoning") or "")
        if expect_json and reasoning_raw:
            cand_r = _strip_json_fences(_strip_think_blocks(reasoning_raw))
            s_idx = cand_r.find("{")
            e_idx = cand_r.rfind("}")
            if s_idx != -1 and e_idx > s_idx:
                maybe_json = cand_r[s_idx : e_idx + 1]
                try:
                    json.loads(maybe_json)
                    content = maybe_json
                except Exception:
                    pass
        if not content:
            has_reasoning = bool(reasoning_raw)
            if has_reasoning:
                raise ValueError("vLLM response content is empty after stripping reasoning blocks.")
            raise ValueError("vLLM response content is empty.")

    raw_usage = data.get("usage") or {}
    p_tok = int(raw_usage.get("prompt_tokens", 0) or 0)
    o_tok = int(raw_usage.get("completion_tokens", 0) or raw_usage.get("output_tokens", 0) or 0)
    t_tok = int(raw_usage.get("total_tokens", p_tok + o_tok) or (p_tok + o_tok))
    details = raw_usage.get("completion_tokens_details") or {}
    r_tok = int(details.get("reasoning_tokens", 0) or 0) if isinstance(details, dict) else 0

    usage: Dict[str, int] = {
        "prompt_tokens": p_tok,
        "output_tokens": o_tok,
        "total_tokens": t_tok,
    }
    if r_tok > 0:
        usage["thoughts_tokens"] = r_tok
    return content, usage


def _extract_messages_text(messages: List[Dict[str, Any]]) -> str:
    """Chat Completions messages에서 모든 텍스트 파트를 추출합니다."""
    chunks: List[str] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            chunks.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    chunks.append(str(part.get("text") or ""))
    return "\n".join(chunks)


def _synthesize_value(annotation: Any, field_name: str = "", context_text: str = "") -> Any:
    """Pydantic 필드 타입 어노테이션에 부합하는 기본/모의 값을 재귀적으로 생성합니다."""
    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin in (Union, getattr(types, "UnionType", object)):
        non_none = [a for a in args if a is not type(None)]
        if not non_none:
            return None
        return _synthesize_value(non_none[0], field_name, context_text)

    if str(origin) == "typing.Literal" or getattr(origin, "__name__", "") == "Literal":
        return args[0] if args else ""

    if origin in (list, List):
        if not args:
            return []
        inner = args[0]
        if isinstance(inner, type) and issubclass(inner, BaseModel):
            return [_synthesize_model_dict(inner, context_text)]
        if inner is int:
            if "box" in field_name.lower():
                return [100, 100, 300, 300]
            return [1]
        if inner is float:
            if "box" in field_name.lower():
                return [100.0, 100.0, 300.0, 300.0]
            return [0.0]
        if inner is str:
            return []
        return []

    if origin in (dict, Dict):
        return {}

    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return _synthesize_model_dict(annotation, context_text)

    if annotation is bool:
        return False
    if annotation is int:
        if "page" in field_name.lower():
            return 1
        return 0
    if annotation is float:
        if "score" in field_name.lower() or "confidence" in field_name.lower():
            return 0.98
        return 0.0
    if annotation is str:
        low = field_name.lower()
        if "headline" in low or "title" in low:
            return "개교 기념 학술 심포지엄 성료"
        if "body" in low:
            return "慶北大學校 개교 기념 학술 심포지엄이 본교 대강당에서 개최되였다."
        if "direction" in low:
            return "horizontal"
        if "page_id" in low:
            return "page_1"
        if "article_id" in low:
            return "art_01"
        if "block_id" in low:
            return "blk_001"
        if "id" in low:
            return "item_01"
        return "mock"
    return None


def _synthesize_model_dict(model_cls: Type[BaseModel], context_text: str = "") -> Dict[str, Any]:
    """임의의 Pydantic BaseModel에 유효한 딕셔너리 데이터를 생성합니다."""
    out: Dict[str, Any] = {}
    for fname, finfo in model_cls.model_fields.items():
        if not finfo.is_required():
            if finfo.default is not None:
                out[fname] = finfo.default
            elif finfo.default_factory is not None:
                out[fname] = finfo.default_factory()
            else:
                out[fname] = None
            continue
        out[fname] = _synthesize_value(finfo.annotation, fname, context_text)
    return out


def _unwrap_list_item_model(annotation: Any) -> Optional[Type[BaseModel]]:
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (Union, getattr(types, "UnionType", object)):
        for a in args:
            res = _unwrap_list_item_model(a)
            if res is not None:
                return res
        return None
    if origin in (list, List) and args:
        inner = args[0]
        if isinstance(inner, type) and issubclass(inner, BaseModel):
            return inner
    return None


def _build_mock_payload_for_schema(
    response_schema: Type[BaseModel],
    prompt_text: str,
) -> Dict[str, Any]:
    """v2 파이프라인 각 단계의 Pydantic 스키마에 맞춘 결정론적 모의 JSON을 생성합니다."""
    schema_name = response_schema.__name__

    if schema_name == "V2VisualRefinementResult":
        block_ids = list(dict.fromkeys(re.findall(r"\b(?:blk|block|vis|img)[_-]?\d+\b", prompt_text)))
        if not block_ids:
            block_ids = ["blk_001"]
        items_field = response_schema.model_fields.get("items")
        item_cls = _unwrap_list_item_model(items_field.annotation) if items_field else None
        items: List[Dict[str, Any]] = []
        for bid in block_ids:
            if item_cls is not None:
                entry = _synthesize_model_dict(item_cls, prompt_text)
                if "block_id" in entry:
                    entry["block_id"] = bid
                if "is_text_banner" in entry:
                    entry["is_text_banner"] = False
                if "asset_type" in entry:
                    entry["asset_type"] = "photo"
                if "tight_box_2d" in entry:
                    entry["tight_box_2d"] = None
                if "caption_text" in entry:
                    entry["caption_text"] = "▲ 교정 행사 기념 사진"
                if "description_ko" in entry:
                    entry["description_ko"] = "교정 행사 기념 사진"
            else:
                entry = {
                    "block_id": bid,
                    "is_text_banner": False,
                    "asset_type": "photo",
                    "tight_box_2d": None,
                    "caption_text": "▲ 교정 행사 기념 사진",
                    "description_ko": "교정 행사 기념 사진",
                }
            items.append(entry)
        return {"items": items}

    if schema_name == "V2Stage1BGroupingSchema":
        t_marks = list(dict.fromkeys(re.findall(r"\bT\d+\b", prompt_text)))
        b_marks = list(dict.fromkeys(re.findall(r"\bB\d+\b", prompt_text)))
        v_marks = list(dict.fromkeys(re.findall(r"\bV\d+\b", prompt_text)))
        c_marks = list(dict.fromkeys(re.findall(r"\bC\d+\b", prompt_text)))
        a_marks = list(dict.fromkeys(re.findall(r"\bA\d+\b", prompt_text)))

        base = _synthesize_model_dict(response_schema, prompt_text)
        for k, val in (
            ("issue_date", "1979-05-28"),
            ("page_num", 1),
            ("issue_number", "제1호"),
            ("masthead", "대학신문"),
        ):
            if k in response_schema.model_fields:
                base[k] = val

        art_field = response_schema.model_fields.get("articles")
        art_cls = _unwrap_list_item_model(art_field.annotation) if art_field else None
        if art_cls is not None:
            art_entry = _synthesize_model_dict(art_cls, prompt_text)
            art_marks = t_marks + b_marks
            if not art_marks and not (v_marks or a_marks):
                art_marks = ["T01", "B01"]
            for fname in art_cls.model_fields:
                fl = fname.lower()
                if fname in ("id", "article_id"):
                    art_entry[fname] = "art_01"
                elif "headline" in fl:
                    art_entry[fname] = "개교 기념 학술 심포지엄 성료"
                elif "direction" in fl:
                    art_entry[fname] = "horizontal"
                elif "title" in fl and "mark" in fl:
                    art_entry[fname] = t_marks or art_marks[:1]
                elif "body" in fl and "mark" in fl:
                    art_entry[fname] = b_marks or art_marks
                elif "caption" in fl and "mark" in fl:
                    art_entry[fname] = c_marks
                elif ("visual" in fl or "image" in fl) and "id" in fl:
                    art_entry[fname] = v_marks
                elif "mark" in fl or "segment" in fl:
                    art_entry[fname] = art_marks
            base["articles"] = [art_entry] if art_marks else []

        std_field = response_schema.model_fields.get("standalone_contents")
        std_cls = _unwrap_list_item_model(std_field.annotation) if std_field else None
        if std_cls is not None and a_marks:
            std_items = []
            for idx, am in enumerate(a_marks, start=1):
                se = _synthesize_model_dict(std_cls, prompt_text)
                for fname in std_cls.model_fields:
                    fl = fname.lower()
                    if fname in ("id", "standalone_id"):
                        se[fname] = f"ad_{idx:02d}"
                    elif "content_type" in fl or "type" == fl:
                        se[fname] = "advertisement"
                    elif "mark" in fl:
                        se[fname] = [am]
                std_items.append(se)
            base["standalone_contents"] = std_items
        elif "standalone_contents" in base:
            base["standalone_contents"] = []

        return base

    if schema_name == "Stage2ADraftResponse":
        if "캡션" in prompt_text:
            return {"draft_text": "▲ 학술 심포지엄 행사 전경"}
        if "독립 지면 요소" in prompt_text:
            return {"draft_text": "신간 도서 안내\n대학출판부 刊 신간 교양총서 발간 안내."}
        return {
            "draft_text": (
                "慶北大學校 개교 기념 학술 심포지엄이 지난 24日 본교 대강당에서 개최되였다. "
                "이날 행사에는 총장 및 교수, 학생 등 300여명이 참석하야 대학 발전과 지역 사회 봉사 방안에 관한 진지한 토론을 벌였다."
            )
        }

    if schema_name == "Stage2CropArticleResult":
        hl_match = re.search(r"표제\s*힌트[^:]*:\s*(.+)", prompt_text)
        headline = hl_match.group(1).strip() if hl_match else "개교 기념 학술 심포지엄 성료"
        if not headline or headline in ("None", "(제목 없음)"):
            headline = "개교 기념 학술 심포지엄 성료"
        text_dir = "vertical" if "조판 방향: vertical" in prompt_text else "horizontal"
        return {
            "headline": headline,
            "subtitle": "대학 발전과 지역 사회 봉사 방안 논의",
            "byline": "김기자",
            "category": "보도",
            "text_direction": text_dir,
            "body_text": (
                "慶北大學校 개교 기념 학술 심포지엄이 지난 24日 본교 대강당에서 개최되였다. "
                "이날 행사에는 총장 및 교수, 학생 등 300여명이 참석하야 대학 발전과 지역 사회 봉사 방안에 관한 진지한 토론을 벌였다."
            ),
            "continuation": None,
            "unreadable_count": 0,
        }

    if schema_name == "Stage2CropChunkResult":
        return {
            "body_text": "이어진 연구 발표에서는 지역 사회와 대학의 협력 방안을 심도 있게 다루었읍니다.",
            "continuation": None,
            "unreadable_count": 0,
        }

    if schema_name == "Stage2CropStandaloneResult":
        title_match = re.search(r"참고\s*제목[^:]*:\s*(.+)", prompt_text)
        title = title_match.group(1).strip() if title_match else "신간 도서 안내"
        if not title or title == "None":
            title = "신간 도서 안내"
        return {
            "title": title,
            "body_text": "대학출판부 刊 신간 교양총서 발간 안내.",
        }

    if schema_name == "Stage2CropCaptionsBatch":
        asset_ids = list(dict.fromkeys(re.findall(r"\b(?:img|vis)[_-]?\d+\b", prompt_text)))
        if not asset_ids:
            asset_ids = ["img_01"]
        return {
            "visual_captions": [
                {
                    "id": aid,
                    "caption": "▲ 학술 심포지엄 행사 전경",
                    "description_ko": "대강당에서 열린 학술 심포지엄 행사 사진",
                }
                for aid in asset_ids
            ]
        }

    if schema_name == "PatchPageSummary":
        page_match = re.search(r"page_id[^:]*:\s*([^\s,\n]+)", prompt_text)
        page_id = page_match.group(1).strip('"\'') if page_match else "page_1"
        art_ids = list(dict.fromkeys(re.findall(r"\bart_\d+\b", prompt_text))) or ["art_01"]
        return {
            "page_id": page_id,
            "articles_reports": [
                {
                    "article_id": aid,
                    "headline_correction": None,
                    "subtitle_correction": None,
                    "corrections": [],
                    "confidence_score": 0.98,
                    "needs_reinspection": False,
                    "reinspection_reason": None,
                }
                for aid in art_ids
            ],
            "captions": None,
        }

    if schema_name == "PatchArticleReport":
        art_ids = list(dict.fromkeys(re.findall(r"\bart_\d+\b", prompt_text)))
        return {
            "article_id": art_ids[0] if art_ids else "art_01",
            "headline_correction": None,
            "subtitle_correction": None,
            "corrections": [],
            "confidence_score": 0.98,
            "needs_reinspection": False,
            "reinspection_reason": None,
        }

    return _synthesize_model_dict(response_schema, prompt_text)


def _is_context_length_400(err_body: str) -> bool:
    low = (err_body or "").lower()
    return any(
        k in low
        for k in (
            "maximum context length",
            "context_length_exceeded",
            "max_tokens",
            "max_model_len",
            "prompt is too long",
            "input_tokens",
        )
    )


def _is_multimodal_unsupported_400(err_body: str) -> bool:
    low = (err_body or "").lower()
    return any(
        k in low
        for k in (
            "does not support multimodal",
            "does not support image",
            "image_url is not supported",
            "multimodal inputs are not supported",
            "unknown part type: image_url",
            "not a multimodal model",
            "vision is not supported",
            "images are not supported",
        )
    )


def _is_schema_related_400(err_body: str) -> bool:
    low = (err_body or "").lower()
    if _is_context_length_400(low) or _is_multimodal_unsupported_400(low):
        return False
    return True


class DualVLLMLoadBalancer:
    """DP=2/TP=2 vLLM OpenAI 호환 엔드포인트에 최소 인플라이트(Least-in-flight) 부하분산 및 자동 장애 조치를 수행합니다."""

    def __init__(
        self,
        endpoints: Optional[List[str]] = None,
        api_key: str = "EMPTY",
        timeout_sec: float = 300.0,
        max_retries: int = 3,
        mock_mode: bool = False,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.mock_mode = bool(mock_mode)
        self.api_key = (api_key or "EMPTY").strip()
        self.timeout_sec = float(timeout_sec)
        self.max_retries = max(0, int(max_retries))
        self._transport = transport

        raw_endpoints = [e for e in (endpoints or []) if (e or "").strip()]
        if not raw_endpoints:
            raw_endpoints = (
                ["http://127.0.0.1:8000/v1", "http://127.0.0.1:8001/v1"]
                if self.mock_mode
                else ["http://127.0.0.1:8000/v1"]
            )
        norm_endpoints = list(dict.fromkeys(_normalize_v1_endpoint(e) for e in raw_endpoints))
        self._endpoints: List[_EndpointState] = [_EndpointState(url=u) for u in norm_endpoints]
        self._rr_cursor: int = 0

        self._client: Optional[httpx.AsyncClient] = None
        self._client_loop: Optional[asyncio.AbstractEventLoop] = None
        self._stale_clients: List[httpx.AsyncClient] = []
        self._client_lock = threading.Lock()
        self._cached_schema_modes: Dict[Tuple[str, str], str] = {}
        self._text_only_models: Set[str] = set()

    @property
    def endpoints(self) -> List[str]:
        return [ep.url for ep in self._endpoints]

    @property
    def in_flight_counts(self) -> Dict[str, int]:
        return {ep.url: ep.in_flight for ep in self._endpoints}

    @property
    def endpoint_health(self) -> Dict[str, bool]:
        return {ep.url: ep.healthy for ep in self._endpoints}

    def _get_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        with self._client_lock:
            if self._client is not None and self._client_loop is loop and not self._client.is_closed:
                return self._client
            if self._client is not None:
                if not self._client.is_closed:
                    self._stale_clients.append(self._client)
                self._client = None
                self._client_loop = None
            timeout = httpx.Timeout(connect=15.0, read=self.timeout_sec, write=60.0, pool=15.0)
            limits = httpx.Limits(max_connections=64, max_keepalive_connections=32)
            kwargs: Dict[str, Any] = {"timeout": timeout, "limits": limits}
            if self._transport is not None:
                kwargs["transport"] = self._transport
            self._client = httpx.AsyncClient(**kwargs)
            self._client_loop = loop
            return self._client

    async def _close_stale_clients(self) -> None:
        with self._client_lock:
            stale = list(self._stale_clients)
            self._stale_clients.clear()
        for old_client in stale:
            if not old_client.is_closed:
                try:
                    await old_client.aclose()
                except Exception:  # noqa: BLE001
                    pass

    async def _ensure_client(self) -> httpx.AsyncClient:
        client = self._get_client()
        if self._stale_clients:
            await self._close_stale_clients()
        return client

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _select_endpoint(self, failed_urls: Set[str]) -> _EndpointState:
        now = time.monotonic()
        candidates = [ep for ep in self._endpoints if ep.url not in failed_urls]
        if not candidates:
            candidates = list(self._endpoints)

        n = len(self._endpoints)

        def _score(ep: _EndpointState) -> Tuple[int, int, int]:
            is_avail = ep.healthy or (now - ep.last_error_ts >= _HEALTH_COOLDOWN_SEC)
            idx = self._endpoints.index(ep)
            tie_break = (idx - self._rr_cursor) % n
            return (0 if is_avail else 1, ep.in_flight, tie_break)

        chosen = min(candidates, key=_score)
        self._rr_cursor = (self._endpoints.index(chosen) + 1) % n
        chosen.in_flight += 1
        chosen.total_requests += 1
        return chosen

    @staticmethod
    def _build_payload(
        model: str,
        messages: List[Dict[str, Any]],
        temperature: float,
        max_tokens: int,
        response_schema: Optional[Type[BaseModel]],
        schema_mode: str,
        extra_body: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if extra_body:
            for k, v in extra_body.items():
                payload[k] = v

        if response_schema is not None and hasattr(response_schema, "model_json_schema"):
            schema_dict = response_schema.model_json_schema()
            if schema_mode == "guided_both":
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": response_schema.__name__,
                        "strict": False,
                        "schema": schema_dict,
                    },
                }
                payload.setdefault("guided_json", schema_dict)
            elif schema_mode == "json_schema":
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": response_schema.__name__,
                        "strict": False,
                        "schema": schema_dict,
                    },
                }
                payload.pop("guided_json", None)
            elif schema_mode == "json_object":
                payload["response_format"] = {"type": "json_object"}
                payload.pop("guided_json", None)
            elif schema_mode == "plain":
                payload.pop("response_format", None)
                payload.pop("guided_json", None)
        else:
            payload.pop("response_format", None)
            if not extra_body or "guided_json" not in extra_body:
                payload.pop("guided_json", None)

        return payload

    @staticmethod
    def _next_schema_mode_on_400(current_mode: str, err_body: str) -> Optional[str]:
        low = (err_body or "").lower()
        if current_mode == "guided_both":
            if "json_schema" in low and "guided_json" not in low:
                return "json_object"
            return "json_schema"
        if current_mode == "json_schema":
            return "json_object"
        if current_mode == "json_object":
            return "plain"
        return None

    async def chat_completion_json(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        response_schema: Optional[Type[BaseModel]] = None,
        temperature: float = 0.0,
        max_tokens: int = 8192,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, Dict[str, int]]:
        """OpenAI 호환 /chat/completions 엔드포인트로 요청을 분산 전송하고 응답 텍스트와 사용량을 반환합니다."""
        if self.mock_mode:
            return self._run_mock(messages=messages, response_schema=response_schema)

        client = await self._ensure_client()
        headers = self._headers()
        cache_key = (model, "default")
        schema_mode = (
            self._cached_schema_modes.get(cache_key, "guided_both")
            if response_schema is not None
            else "plain"
        )
        failed_urls: Set[str] = set()
        max_attempts = max(1, self.max_retries + 1)
        retry_round = 0
        last_exc: Optional[BaseException] = None

        attempt = 0
        schema_downgrades = 0
        token_downgrades = 0
        cur_max_tokens = max(256, int(max_tokens))
        while attempt < max_attempts:
            ep = self._select_endpoint(failed_urls)
            url = f"{ep.url}/chat/completions"
            payload = self._build_payload(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=cur_max_tokens,
                response_schema=response_schema,
                schema_mode=schema_mode,
                extra_body=extra_body,
            )
            try:
                resp = await client.post(url, headers=headers, json=payload)

                if resp.status_code == 400:
                    if _is_context_length_400(resp.text) and token_downgrades < 2 and cur_max_tokens > 512:
                        next_max = max(512, cur_max_tokens // 2)
                        logger.warning(
                            "[v2-pool] HTTP 400 context length on %s (%s); reducing max_tokens %d -> %d",
                            ep.url,
                            model,
                            cur_max_tokens,
                            next_max,
                        )
                        cur_max_tokens = next_max
                        token_downgrades += 1
                        # 컨텍스트 길이 복구는 스키마 문제가 아니므로,
                        # 이후 스키마 400 폴백 기회가 줄지 않도록 카운터를 리셋합니다.
                        schema_downgrades = 0
                        continue
                    if (
                        response_schema is not None
                        and _is_schema_related_400(resp.text)
                        and schema_downgrades < 3
                    ):
                        next_mode = self._next_schema_mode_on_400(schema_mode, resp.text)
                        if next_mode is not None and next_mode != schema_mode:
                            logger.warning(
                                "[v2-pool] HTTP 400 on %s (%s); downgrading schema mode %s -> %s",
                                ep.url,
                                model,
                                schema_mode,
                                next_mode,
                            )
                            schema_mode = next_mode
                            schema_downgrades += 1
                            continue

                if resp.status_code in _TRANSIENT_STATUS_CODES:
                    ep.healthy = False
                    ep.consecutive_failures += 1
                    ep.last_error_ts = time.monotonic()
                    failed_urls.add(ep.url)
                    last_exc = httpx.HTTPStatusError(
                        f"HTTP {resp.status_code} from {url}",
                        request=resp.request,
                        response=resp,
                    )
                    attempt += 1
                    if attempt >= max_attempts:
                        break
                    if len(failed_urls) < len(self._endpoints):
                        continue
                    failed_urls.clear()
                    wait_s = min(1.0 * (2 ** retry_round), 15.0) * random.uniform(0.85, 1.15)
                    retry_round += 1
                    await asyncio.sleep(wait_s)
                    continue

                resp.raise_for_status()
                ep.healthy = True
                ep.consecutive_failures = 0
                if response_schema is not None and schema_downgrades > 0:
                    self._cached_schema_modes[cache_key] = schema_mode
                return _extract_chat_text_and_usage(
                    resp.json(),
                    expect_json=(response_schema is not None),
                )
            except _FAILOVER_EXCEPTIONS as net_err:
                ep.healthy = False
                ep.consecutive_failures += 1
                ep.last_error_ts = time.monotonic()
                failed_urls.add(ep.url)
                last_exc = net_err
                attempt += 1
                logger.warning(
                    "[v2-pool] Failover from %s (%s: %s) attempt %d/%d",
                    ep.url,
                    type(net_err).__name__,
                    net_err,
                    attempt,
                    max_attempts,
                )
                if attempt >= max_attempts:
                    break
                if len(failed_urls) < len(self._endpoints):
                    continue
                failed_urls.clear()
                wait_s = min(1.0 * (2 ** retry_round), 15.0) * random.uniform(0.85, 1.15)
                retry_round += 1
                await asyncio.sleep(wait_s)
            finally:
                ep.in_flight = max(0, ep.in_flight - 1)

        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"vLLM call failed for model {model!r} after {max_attempts} attempts")

    async def infer_multimodal_json(
        self,
        model: str,
        images: List[Image.Image],
        system_prompt: str,
        user_prompt: str,
        response_schema: Optional[Type[BaseModel]] = None,
        temperature: float = 0.0,
        max_tokens: int = 8192,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, Dict[str, int]]:
        """PIL 이미지 목록을 JPEG Base64로 인코딩하여 멀티모달 JSON/텍스트 추론을 수행합니다."""
        base_messages: List[Dict[str, Any]] = []
        if system_prompt:
            base_messages.append({"role": "system", "content": system_prompt})

        if self.mock_mode:
            prompt_text = user_prompt
            user_content: List[Dict[str, Any]] = [{"type": "text", "text": prompt_text}]
            use_images = False
        else:
            prompt_text = f"{user_prompt}{_schema_hint_text(response_schema)}"
            use_images = bool(images) and (model not in self._text_only_models)
            if use_images:
                user_content = [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{_encode_pil_image_jpeg_b64(img)}"},
                    }
                    for img in images
                ]
                user_content.append({"type": "text", "text": prompt_text})
            else:
                user_content = [{"type": "text", "text": prompt_text}]

        messages = [*base_messages, {"role": "user", "content": user_content}]
        try:
            return await self.chat_completion_json(
                model=model,
                messages=messages,
                response_schema=response_schema,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body=extra_body,
            )
        except httpx.HTTPStatusError as exc:
            err_body = exc.response.text if exc.response is not None else ""
            if (
                use_images
                and exc.response is not None
                and exc.response.status_code == 400
                and _is_multimodal_unsupported_400(err_body)
            ):
                logger.warning(
                    "[v2-pool] Model %s rejected multimodal image_url; caching text-only fallback.",
                    model,
                )
                self._text_only_models.add(model)
                fallback_messages = [
                    *base_messages,
                    {"role": "user", "content": [{"type": "text", "text": prompt_text}]},
                ]
                return await self.chat_completion_json(
                    model=model,
                    messages=fallback_messages,
                    response_schema=response_schema,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    extra_body=extra_body,
                )
            raise

    def _run_mock(
        self,
        messages: List[Dict[str, Any]],
        response_schema: Optional[Type[BaseModel]],
    ) -> Tuple[str, Dict[str, int]]:
        ep = self._select_endpoint(set())
        try:
            prompt_text = _extract_messages_text(messages)
            if response_schema is None:
                text = (
                    "慶北大學校 개교 기념 학술 심포지엄이 지난 24日 본교 대강당에서 개최되였다. "
                    "이날 행사에는 총장 및 교수, 학생 등 300여명이 참석하야 대학 발전과 지역 사회 봉사 방안에 관한 진지한 토론을 벌였다."
                )
                return text, {"prompt_tokens": 512, "output_tokens": 96, "total_tokens": 608}

            payload = _build_mock_payload_for_schema(response_schema, prompt_text)
            try:
                validated = response_schema.model_validate(payload)
            except Exception:
                fallback_payload = _synthesize_model_dict(response_schema, prompt_text)
                fallback_payload.update({k: v for k, v in payload.items() if k in response_schema.model_fields})
                validated = response_schema.model_validate(fallback_payload)

            return (
                validated.model_dump_json(),
                {"prompt_tokens": 640, "output_tokens": 180, "total_tokens": 820},
            )
        finally:
            ep.in_flight = max(0, ep.in_flight - 1)

    async def check_health(self) -> Dict[str, bool]:
        """등록된 모든 vLLM 엔드포인트의 상태를 병렬로 확인합니다."""
        if self.mock_mode:
            for ep in self._endpoints:
                ep.healthy = True
            return {ep.url: True for ep in self._endpoints}

        client = await self._ensure_client()

        async def _probe(ep: _EndpointState) -> Tuple[str, bool]:
            root = _endpoint_root(ep.url)
            try:
                resp = await client.get(f"{root}/health", timeout=5.0)
                if resp.status_code == 200:
                    ep.healthy = True
                    ep.consecutive_failures = 0
                    return ep.url, True
                m_resp = await client.get(f"{ep.url}/models", headers=self._headers(), timeout=5.0)
                ok = m_resp.status_code == 200
                ep.healthy = ok
                if ok:
                    ep.consecutive_failures = 0
                else:
                    ep.last_error_ts = time.monotonic()
                return ep.url, ok
            except Exception:  # noqa: BLE001
                ep.healthy = False
                ep.last_error_ts = time.monotonic()
                return ep.url, False

        results = await asyncio.gather(*(_probe(ep) for ep in self._endpoints))
        return dict(results)

    async def aclose(self) -> None:
        """내부 httpx.AsyncClient 연결 풀을 닫습니다."""
        with self._client_lock:
            clients_to_close: List[httpx.AsyncClient] = list(self._stale_clients)
            self._stale_clients.clear()
            if self._client is not None:
                clients_to_close.append(self._client)
                self._client = None
                self._client_loop = None

        for client_obj in clients_to_close:
            if not client_obj.is_closed:
                try:
                    await client_obj.aclose()
                except Exception:  # noqa: BLE001
                    pass

    async def __aenter__(self) -> DualVLLMLoadBalancer:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()
