"""gp-newspaper-ocr v1: Sidebar engine card and top studio header badge views."""

from __future__ import annotations

import html
from typing import Any, Callable, Dict, Tuple

from gp_newspaper_ocr.config import has_vlm_credentials, is_openrouter_model, settings
from gp_newspaper_ocr.engine.local_llm import check_local_llm_health, is_local_model
from gp_newspaper_ocr.engine.verifier import is_exaone_model

__all__ = [
    "build_v1_sidebar_engine_card_html",
    "get_v1_header_badges_html",
    "render_v1_sidebar_engine_card",
]


def _extract_v1_ui_fields(ai_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize v1 AI configuration fields with safe defaults from settings."""
    return {
        "gemini_api_key": str(ai_cfg.get("gemini_api_key", settings.gemini_api_key) or ""),
        "openrouter_api_key": str(
            ai_cfg.get("openrouter_api_key", settings.openrouter_api_key) or ""
        ),
        "exaone_api_key": str(ai_cfg.get("exaone_api_key", settings.exaone_api_key) or ""),
        "model": str(ai_cfg.get("model", settings.default_model) or settings.default_model),
        "verifier_model": str(
            ai_cfg.get("verifier_model", settings.verifier_model) or settings.verifier_model
        ),
        "verifier_fallback_model": str(
            ai_cfg.get("verifier_fallback_model", settings.verifier_fallback_model) or ""
        ),
        "enable_ai_verification": bool(
            ai_cfg.get("enable_ai_verification", settings.enable_ai_verification)
        ),
        "media_resolution": str(
            ai_cfg.get("media_resolution", settings.vlm_media_resolution)
            or settings.vlm_media_resolution
        ),
        "reocr_mode": str(ai_cfg.get("reocr_mode", settings.reocr_mode) or settings.reocr_mode),
        "exaone_effort": str(
            ai_cfg.get("exaone_effort", settings.exaone_reasoning_effort)
            or settings.exaone_reasoning_effort
        ),
        "auto_route_pdf": bool(ai_cfg.get("auto_route_pdf", settings.auto_route_pdf_to_flash)),
        "pdf_routing_model": str(
            ai_cfg.get("pdf_routing_model", settings.pdf_routing_model)
            or settings.pdf_routing_model
        ),
        "workers": int(ai_cfg.get("workers", settings.max_concurrent_workers)),
    }


def _resolve_local_llm_tuple(
    cached_local_status_fn: Callable[[str, str], tuple],
    verifier_model: str,
    local_llm_base_url: str,
) -> tuple:
    eff_url = local_llm_base_url or settings.local_llm_base_url
    if cached_local_status_fn is not None:
        res = cached_local_status_fn(verifier_model, eff_url)
        if isinstance(res, tuple) and len(res) >= 4:
            return res[:4]
    h = check_local_llm_health(verifier_model, base_url=eff_url, timeout=2.0)
    return h.ok, h.model_present, h.loaded_context, h.summary


def build_v1_sidebar_engine_card_html(
    ai_cfg: Dict[str, Any],
    cached_local_status_fn: Callable[[str, str], tuple],
    local_llm_base_url: str,
) -> str:
    """Build HTML for the v1 sidebar AI engine configuration card."""
    f = _extract_v1_ui_fields(ai_cfg)
    curr_gemini_key = f["gemini_api_key"]
    curr_openrouter_key = f["openrouter_api_key"]
    curr_exaone_key = f["exaone_api_key"]
    curr_model = f["model"]
    curr_verifier_model = f["verifier_model"]
    curr_verifier_fallback_model = f["verifier_fallback_model"]
    curr_enable_ai_verification = f["enable_ai_verification"]
    curr_media_resolution = f["media_resolution"]
    curr_reocr_mode = f["reocr_mode"]
    curr_exaone_effort = f["exaone_effort"]
    curr_auto_route_pdf = f["auto_route_pdf"]
    curr_pdf_routing_model = f["pdf_routing_model"]
    curr_workers = f["workers"]

    has_key = has_vlm_credentials(curr_model, curr_gemini_key, curr_openrouter_key)
    has_exaone_key = bool(curr_exaone_key)
    verifier_uses_exaone = is_exaone_model(curr_verifier_model)
    verifier_uses_openrouter = is_openrouter_model(curr_verifier_model)

    if curr_model.lower().startswith("mock"):
        gemini_badge_html = '<span class="shadcn-badge badge-secondary">🧪 Mock</span>'
    elif is_openrouter_model(curr_model):
        if has_key:
            gemini_badge_html = '<span class="shadcn-badge badge-sky">🟣 OpenRouter 연결됨</span>'
        else:
            gemini_badge_html = (
                '<span class="shadcn-badge badge-warning">⚠️ OpenRouter 키 미설정</span>'
            )
    elif has_key:
        gemini_badge_html = '<span class="shadcn-badge badge-success">🟢 연결됨</span>'
    else:
        gemini_badge_html = '<span class="shadcn-badge badge-warning">⚠️ 키 미설정</span>'

    exaone_badge_html = ""
    if not curr_enable_ai_verification:
        exaone_badge_html = (
            '<div style="margin-top:6px;"><span class="shadcn-badge badge-secondary">'
            "⏸️ 2차 AI 교열 비활성화</span></div>"
        )
    elif is_local_model(curr_verifier_model):
        l_ok, l_present, _l_ctx, l_summary = _resolve_local_llm_tuple(
            cached_local_status_fn, curr_verifier_model, local_llm_base_url
        )
        if l_ok and l_present:
            exaone_badge_html = (
                f'<div style="margin-top:6px;"><span class="shadcn-badge badge-sky">'
                f"🖥️ 로컬 GPU 연결 ({html.escape(str(l_summary), quote=False)})</span></div>"
            )
        else:
            fb_note = html.escape((curr_verifier_fallback_model or "").strip() or "없음", quote=False)
            exaone_badge_html = (
                f'<div style="margin-top:6px;"><span class="shadcn-badge badge-warning">'
                f"⚠️ 로컬 LLM 사용 불가 · 폴백: {fb_note}</span></div>"
            )
    elif verifier_uses_openrouter:
        if (curr_openrouter_key or "").strip():
            exaone_badge_html = (
                '<div style="margin-top:6px;"><span class="shadcn-badge badge-sky">'
                "🟣 OpenRouter 2차 교열 연결됨</span></div>"
            )
        else:
            exaone_badge_html = (
                '<div style="margin-top:6px;"><span class="shadcn-badge badge-warning">'
                "⚠️ OpenRouter 키 필요</span></div>"
            )
    elif verifier_uses_exaone:
        if has_exaone_key:
            exaone_badge_html = (
                f'<div style="margin-top:6px;"><span class="shadcn-badge badge-sky">'
                f"🟢 K-EXAONE 2.5 연결 (effort: {html.escape(curr_exaone_effort, quote=False)})"
                "</span></div>"
            )
        else:
            exaone_badge_html = (
                '<div style="margin-top:6px;"><span class="shadcn-badge badge-warning">'
                "⚠️ EXAONE 키 필요 (docs.exaone.ai)</span></div>"
            )
        if str(curr_exaone_effort).strip().lower() != "low":
            exaone_badge_html += (
                f'<div style="margin-top:4px;"><span class="shadcn-badge badge-warning">'
                f"⚠️ EXAONE '{html.escape(curr_exaone_effort, quote=False)}' 매우 느림 (low 권장)</span></div>"
            )

    if curr_auto_route_pdf:
        exaone_badge_html += (
            f'<div style="margin-top:4px;"><span class="shadcn-badge badge-secondary">'
            f"📄 PDF 자동 라우팅 ({html.escape(curr_pdf_routing_model, quote=False)})</span></div>"
        )

    vlm_display_short = html.escape(curr_model, quote=False)
    verifier_display = (
        html.escape(curr_verifier_model, quote=False) if curr_enable_ai_verification else "OFF"
    )
    res_reocr_display = (
        f"{html.escape(curr_media_resolution, quote=False)} · "
        f"{html.escape(curr_reocr_mode, quote=False)}"
    )

    return f"""
        <div class="sidebar-section-card">
            <div class="sidebar-section-title">
                <span>🤖 AI 엔진 구성</span>
                {gemini_badge_html}
            </div>
            <div class="sidebar-kv-row">
                <span class="sidebar-kv-label">1차 비전</span>
                <span class="sidebar-kv-val">{vlm_display_short}</span>
            </div>
            <div class="sidebar-kv-row">
                <span class="sidebar-kv-label">2차 교열</span>
                <span class="sidebar-kv-val">{verifier_display}</span>
            </div>
            <div class="sidebar-kv-row">
                <span class="sidebar-kv-label">해상도/보정</span>
                <span class="sidebar-kv-val">{res_reocr_display}</span>
            </div>
            <div class="sidebar-kv-row">
                <span class="sidebar-kv-label">병렬 워커</span>
                <span class="sidebar-kv-val">{curr_workers} threads</span>
            </div>
            {exaone_badge_html}
        </div>
        """


def get_v1_header_badges_html(ai_cfg: Dict[str, Any]) -> Tuple[str, str]:
    """Return (hero_desc_text, pills_html) for the v1 top studio header bar."""
    f = _extract_v1_ui_fields(ai_cfg)
    curr_gemini_key = f["gemini_api_key"]
    curr_openrouter_key = f["openrouter_api_key"]
    curr_model = f["model"]
    curr_verifier_model = f["verifier_model"]
    curr_enable_ai_verification = f["enable_ai_verification"]
    curr_media_resolution = f["media_resolution"]
    curr_reocr_mode = f["reocr_mode"]
    curr_workers = f["workers"]

    is_mock_active = not has_vlm_credentials(curr_model, curr_gemini_key, curr_openrouter_key)
    ver_free_tag = " (무료)" if is_exaone_model(curr_verifier_model) else ""
    vlm_header_label = html.escape(curr_model, quote=False)
    verifier_header_label = (
        f"{html.escape(curr_verifier_model, quote=False)}{ver_free_tag}"
        if curr_enable_ai_verification
        else "OFF"
    )
    mode_badge = (
        '<span class="shadcn-badge badge-secondary">🧪 Mock 시뮬레이션</span>'
        if is_mock_active
        else (
            f'<span class="shadcn-badge badge-blue">OCR: {vlm_header_label}</span> '
            f'<span class="shadcn-badge badge-sky">2차 교열: {verifier_header_label}</span>'
        )
    )
    hero_desc_text = (
        f"{html.escape(curr_model, quote=False)} 비전 레이아웃 파싱 · "
        f"{html.escape(curr_verifier_model, quote=False)} 오독 자동 교열 · "
        "한자-한글 병기 · 10배 딥 줌 검수"
    )
    pills_html = (
        '<span class="ai-status-pulse"></span>\n'
        f"                {mode_badge}\n"
        f'                <span class="shadcn-badge badge-outline">해상도 {html.escape(curr_media_resolution, quote=False)}</span>\n'
        f'                <span class="shadcn-badge badge-outline">크롭 재독해 {html.escape(curr_reocr_mode, quote=False)}</span>\n'
        f'                <span class="shadcn-badge badge-outline">워커 {curr_workers}개</span>'
    )
    return hero_desc_text, pills_html


def render_v1_sidebar_engine_card(
    ai_cfg: Dict[str, Any],
    cached_local_status_fn: Callable[[str, str], tuple],
    local_llm_base_url: str,
) -> None:
    """Render the v1 sidebar AI engine card and guidance caption in Streamlit."""
    import streamlit as st

    card_html = build_v1_sidebar_engine_card_html(
        ai_cfg,
        cached_local_status_fn,
        local_llm_base_url,
    )
    st.markdown(card_html, unsafe_allow_html=True)
    st.caption(
        "💡 모델·API 키·OpenRouter 설정은 상단 **[⚙️ AI 모델 · 설정]** 탭에서 간편하게 변경하세요."
    )
