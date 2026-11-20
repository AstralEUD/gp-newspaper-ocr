"""OpenRouter 통합 API(OpenAI 호환 Chat Completions) 공통 클라이언트 헬퍼.

1차 멀티모달 VLM/OCR(GeminiVisionEngine) 및 2차 텍스트·캡션 교열(AITextVerifier)에서
동일한 인증 헤더, 구조화 JSON 폴백, 추론 옵션, 사용량 추출 및 재시도 로직을 공유합니다.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import httpx

from gp_newspaper_ocr.config import (
    OPENROUTER_DEFAULT_BASE_URL,
    parse_openrouter_model_id,
    settings,
)

logger = logging.getLogger(__name__)

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}


def build_openrouter_headers(
    api_key: str,
    site_url: Optional[str] = None,
    app_name: Optional[str] = None,
) -> Dict[str, str]:
    """OpenRouter API 호출에 필요한 인증 및 식별 헤더를 구성합니다."""
    headers: Dict[str, str] = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
    }
    eff_site = (site_url if site_url is not None else getattr(settings, "openrouter_site_url", "")) or ""
    eff_app = (app_name if app_name is not None else getattr(settings, "openrouter_app_name", "gp-newspaper-ocr")) or ""
    if eff_site.strip():
        headers["HTTP-Referer"] = eff_site.strip()
    if eff_app.strip():
        headers["X-Title"] = eff_app.strip()
    return headers


def _extract_message_text(message: Dict[str, Any]) -> str:
    raw_content = message.get("content")
    if isinstance(raw_content, str):
        text = raw_content
    elif isinstance(raw_content, list):
        parts: List[str] = []
        for item in raw_content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        text = "".join(parts)
    else:
        text = ""
    return _THINK_TAG_RE.sub("", text).strip()


def extract_openrouter_text_and_usage(data: Dict[str, Any]) -> Tuple[str, Dict[str, int]]:
    """OpenRouter Chat Completions 응답 JSON에서 본문 텍스트와 토큰 사용량을 추출합니다."""
    choices = data.get("choices") or []
    if not choices:
        err = data.get("error")
        if err:
            raise ValueError(f"OpenRouter API 오류 응답: {err}")
        raise ValueError(f"OpenRouter 응답에 choices가 비어 있습니다: {data}")

    message = (choices[0] or {}).get("message") or {}
    content = _extract_message_text(message)
    if not content:
        has_reasoning = bool(message.get("reasoning") or message.get("reasoning_content"))
        if has_reasoning:
            raise ValueError("OpenRouter 응답 content가 비어 있습니다(추론 토큰으로 max_tokens 소진 가능성).")
        raise ValueError("OpenRouter 응답 본문(content)이 비어 있습니다.")

    raw_usage = data.get("usage") or {}
    p_tok = int(raw_usage.get("prompt_tokens", 0) or 0)
    o_tok = int(raw_usage.get("completion_tokens", 0) or raw_usage.get("output_tokens", 0) or 0)
    t_tok = int(raw_usage.get("total_tokens", p_tok + o_tok) or (p_tok + o_tok))
    details = raw_usage.get("completion_tokens_details") or {}
    r_tok = int(details.get("reasoning_tokens", 0) or 0) if isinstance(details, dict) else 0

    usage_info: Dict[str, int] = {
        "prompt_tokens": p_tok,
        "output_tokens": o_tok,
        "total_tokens": t_tok,
    }
    if r_tok > 0:
        usage_info["thoughts_tokens"] = r_tok
    return content, usage_info


def to_gemini_compatible_response(content: str, usage_info: Dict[str, int]) -> SimpleNamespace:
    """OpenRouter 응답을 GeminiVisionEngine 파서와 호환되는 SimpleNamespace로 감쌉니다."""
    p_tok = int(usage_info.get("prompt_tokens", 0) or 0)
    o_tok = int(usage_info.get("output_tokens", 0) or 0)
    r_tok = int(usage_info.get("thoughts_tokens", 0) or 0)
    t_tok = int(usage_info.get("total_tokens", p_tok + o_tok) or (p_tok + o_tok))
    # Gemini _extract_usage는 candidates + thoughts를 합산하므로 중복 합산을 방지
    cand_tok = max(0, o_tok - r_tok) if r_tok > 0 and o_tok >= r_tok else o_tok
    meta = SimpleNamespace(
        prompt_token_count=p_tok,
        candidates_token_count=cand_tok,
        thoughts_token_count=r_tok,
        total_token_count=t_tok,
    )
    return SimpleNamespace(text=content, usage_metadata=meta)


def _schema_hint_text(response_schema: Any) -> str:
    if response_schema is None or not hasattr(response_schema, "model_json_schema"):
        return ""
    schema_json = json.dumps(response_schema.model_json_schema(), ensure_ascii=False)
    return (
        "\n\n[필수 JSON 출력 스키마]\n"
        "마크다운 코드펜스나 부가 설명 없이 아래 JSON Schema를 준수하는 단일 JSON 객체만 출력하십시오:\n"
        f"{schema_json}"
    )


def build_openrouter_vlm_messages(
    images_b64: List[str],
    user_prompt: str,
    system_instruction: str = "",
    response_schema: Any = None,
) -> List[Dict[str, Any]]:
    """멀티모달 이미지(base64 JPEG)와 프롬프트를 OpenRouter Chat Completions messages 형식으로 변환합니다."""
    messages: List[Dict[str, Any]] = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})

    prompt_with_schema = f"{user_prompt}{_schema_hint_text(response_schema)}"
    user_parts: List[Dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
        for b64 in images_b64
    ]
    user_parts.append({"type": "text", "text": prompt_with_schema})
    messages.append({"role": "user", "content": user_parts})
    return messages


def _parse_retry_after(headers: Any, default_delay: float) -> float:
    try:
        raw = headers.get("Retry-After") or headers.get("retry-after")
        if raw is not None:
            return max(0.5, min(float(raw), 30.0))
    except Exception:
        pass
    return min(default_delay, 30.0)


def get_openrouter_provider_routing(model_id: str) -> Optional[Dict[str, Any]]:
    """특정 OpenRouter 모델에 대해 고정 엔드포인트(provider pinning) 라우팅 설정을 반환합니다."""
    norm = parse_openrouter_model_id(model_id).lower()
    if norm == "tencent/hy4":
        return {
            "only": ["tencent/fp4"],
            "allow_fallbacks": False,
        }
    return None


def _build_chat_payload(
    model_id: str,
    messages: List[Dict[str, Any]],
    temperature: float,
    max_tokens: int,
    response_schema: Any = None,
    rf_mode: str = "json_schema",
    reasoning_effort: Optional[str] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    provider_cfg = get_openrouter_provider_routing(model_id)
    if provider_cfg is not None:
        payload["provider"] = provider_cfg
    if rf_mode == "json_schema" and response_schema is not None and hasattr(response_schema, "model_json_schema"):
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": response_schema.__name__,
                "strict": False,
                "schema": response_schema.model_json_schema(),
            },
        }
    elif rf_mode == "json_object":
        payload["response_format"] = {"type": "json_object"}

    eff = (reasoning_effort or "").strip().lower()
    if eff in {"off", "none"}:
        payload["reasoning"] = {"effort": "none"}
    elif eff in {"low", "medium", "high", "xhigh"}:
        payload["reasoning"] = {"effort": eff}
    return payload


def _handle_400_downgrade(
    err_body: str,
    rf_mode: str,
    include_reasoning: bool,
) -> Tuple[Optional[str], Optional[bool]]:
    """HTTP 400 응답 시 미지원 고급 파라미터를 한 단계씩 낮춰 재시도 가능 여부를 반환합니다."""
    low = (err_body or "").lower()
    if include_reasoning and any(kw in low for kw in ("reasoning", "effort", "thinking")):
        return rf_mode, False
    if rf_mode == "json_schema" and any(kw in low for kw in ("response_format", "json_schema", "schema")):
        return "json_object", include_reasoning
    if rf_mode == "json_object" and "response_format" in low:
        return "none", include_reasoning
    return None, None


def call_openrouter_chat_sync(
    api_key: str,
    model_name: str,
    messages: List[Dict[str, Any]],
    base_url: str = OPENROUTER_DEFAULT_BASE_URL,
    response_schema: Any = None,
    temperature: float = 0.1,
    max_tokens: int = 32768,
    reasoning_effort: Optional[str] = None,
    max_retries: int = 3,
    timeout_sec: float = 300.0,
) -> Tuple[str, Dict[str, int]]:
    """OpenRouter Chat Completions API를 동기 방식으로 호출합니다."""
    url = f"{(base_url or OPENROUTER_DEFAULT_BASE_URL).rstrip('/')}/chat/completions"
    headers = build_openrouter_headers(api_key)
    model_id = parse_openrouter_model_id(model_name)

    rf_mode = "json_schema" if response_schema is not None else "json_object"
    include_reasoning = bool((reasoning_effort or "").strip().lower() in {"off", "none", "low", "medium", "high", "xhigh"})
    delay = 2.0
    timeout = httpx.Timeout(connect=15.0, read=timeout_sec, write=60.0, pool=15.0)

    with httpx.Client(timeout=timeout) as client:
        for attempt in range(1, max_retries + 2):
            payload = _build_chat_payload(
                model_id=model_id,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_schema=response_schema,
                rf_mode=rf_mode,
                reasoning_effort=reasoning_effort if include_reasoning else None,
            )
            try:
                resp = client.post(url, headers=headers, json=payload)
                if resp.status_code == 400:
                    next_rf, next_reas = _handle_400_downgrade(resp.text, rf_mode, include_reasoning)
                    if next_rf is not None and (next_rf != rf_mode or next_reas != include_reasoning):
                        logger.warning(
                            f"[OpenRouter] 모델({model_id}) 400 파라미터 폴백: rf={rf_mode}->{next_rf}, reasoning={include_reasoning}->{next_reas}"
                        )
                        rf_mode = next_rf
                        include_reasoning = bool(next_reas)
                        continue
                if resp.status_code in _TRANSIENT_STATUS_CODES and attempt <= max_retries:
                    wait_s = _parse_retry_after(resp.headers, delay) * random.uniform(0.85, 1.15)
                    logger.warning(
                        f"[OpenRouter] HTTP {resp.status_code} 일시적 오류({model_id}). {wait_s:.1f}초 후 재시도 ({attempt}/{max_retries})..."
                    )
                    time.sleep(wait_s)
                    delay = min(delay * 2.0, 30.0)
                    continue
                resp.raise_for_status()
                return extract_openrouter_text_and_usage(resp.json())
            except (httpx.TimeoutException, httpx.TransportError) as net_err:
                if attempt <= max_retries:
                    wait_s = delay * random.uniform(0.85, 1.15)
                    logger.warning(
                        f"[OpenRouter] 네트워크/타임아웃({type(net_err).__name__}). {wait_s:.1f}초 후 재시도 ({attempt}/{max_retries})..."
                    )
                    time.sleep(wait_s)
                    delay = min(delay * 2.0, 30.0)
                    continue
                raise

    raise RuntimeError(f"OpenRouter API 호출({model_id})이 재시도 횟수를 초과하여 실패했습니다.")


async def call_openrouter_chat_async(
    api_key: str,
    model_name: str,
    messages: List[Dict[str, Any]],
    base_url: str = OPENROUTER_DEFAULT_BASE_URL,
    response_schema: Any = None,
    temperature: float = 0.1,
    max_tokens: int = 32768,
    reasoning_effort: Optional[str] = None,
    max_retries: int = 3,
    timeout_sec: float = 300.0,
) -> Tuple[str, Dict[str, int]]:
    """OpenRouter Chat Completions API를 비동기 방식으로 호출합니다."""
    url = f"{(base_url or OPENROUTER_DEFAULT_BASE_URL).rstrip('/')}/chat/completions"
    headers = build_openrouter_headers(api_key)
    model_id = parse_openrouter_model_id(model_name)

    rf_mode = "json_schema" if response_schema is not None else "json_object"
    include_reasoning = bool((reasoning_effort or "").strip().lower() in {"off", "none", "low", "medium", "high", "xhigh"})
    delay = 2.0
    timeout = httpx.Timeout(connect=15.0, read=timeout_sec, write=60.0, pool=15.0)

    async with httpx.AsyncClient(timeout=timeout) as client:
        for attempt in range(1, max_retries + 2):
            payload = _build_chat_payload(
                model_id=model_id,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_schema=response_schema,
                rf_mode=rf_mode,
                reasoning_effort=reasoning_effort if include_reasoning else None,
            )
            try:
                resp = await client.post(url, headers=headers, json=payload)
                if resp.status_code == 400:
                    next_rf, next_reas = _handle_400_downgrade(resp.text, rf_mode, include_reasoning)
                    if next_rf is not None and (next_rf != rf_mode or next_reas != include_reasoning):
                        logger.warning(
                            f"[OpenRouter] 비동기 모델({model_id}) 400 파라미터 폴백: rf={rf_mode}->{next_rf}, reasoning={include_reasoning}->{next_reas}"
                        )
                        rf_mode = next_rf
                        include_reasoning = bool(next_reas)
                        continue
                if resp.status_code in _TRANSIENT_STATUS_CODES and attempt <= max_retries:
                    wait_s = _parse_retry_after(resp.headers, delay) * random.uniform(0.85, 1.15)
                    logger.warning(
                        f"[OpenRouter] 비동기 HTTP {resp.status_code} 일시적 오류({model_id}). {wait_s:.1f}초 후 재시도 ({attempt}/{max_retries})..."
                    )
                    await asyncio.sleep(wait_s)
                    delay = min(delay * 2.0, 30.0)
                    continue
                resp.raise_for_status()
                return extract_openrouter_text_and_usage(resp.json())
            except (httpx.TimeoutException, httpx.TransportError) as net_err:
                if attempt <= max_retries:
                    wait_s = delay * random.uniform(0.85, 1.15)
                    logger.warning(
                        f"[OpenRouter] 비동기 네트워크/타임아웃({type(net_err).__name__}). {wait_s:.1f}초 후 재시도 ({attempt}/{max_retries})..."
                    )
                    await asyncio.sleep(wait_s)
                    delay = min(delay * 2.0, 30.0)
                    continue
                raise

    raise RuntimeError(f"OpenRouter 비동기 API 호출({model_id})이 재시도 횟수를 초과하여 실패했습니다.")


def check_openrouter_health(
    api_key: str,
    base_url: str = OPENROUTER_DEFAULT_BASE_URL,
    timeout: float = 5.0,
) -> Tuple[bool, str]:
    """OpenRouter API 키 유효성 및 연결 상태를 간단히 확인합니다."""
    key = (api_key or "").strip()
    if not key:
        return False, "OPENROUTER_API_KEY가 비어 있습니다."
    root = (base_url or OPENROUTER_DEFAULT_BASE_URL).rstrip("/")
    headers = build_openrouter_headers(key)
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.get(f"{root}/auth/key", headers=headers)
            if resp.status_code == 200:
                data = resp.json().get("data") or {}
                label = data.get("label") or "연결 성공"
                limit_rem = data.get("limit_remaining")
                if limit_rem is not None:
                    return True, f"연결 성공 ({label}, 잔여 한도: ${float(limit_rem):.4f})"
                return True, f"연결 성공 ({label})"
            if resp.status_code in {401, 403}:
                return False, f"인증 실패 (HTTP {resp.status_code})"
            # 커스텀 프록시 등 /auth/key 미지원 엔드포인트는 /models 로 확인
            m_resp = client.get(f"{root}/models", headers=headers)
            if m_resp.status_code == 200:
                return True, "연결 성공 (/models 응답 정상)"
            return False, f"HTTP {m_resp.status_code}"
    except Exception as exc:
        return False, f"연결 오류: {type(exc).__name__}: {exc}"
