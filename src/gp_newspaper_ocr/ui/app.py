from __future__ import annotations

import os
import sys
import re
import json
import html
import difflib
import asyncio
import threading
import zipfile
from pathlib import Path
from typing import List, Dict, Any, Optional, Union, Tuple
from PIL import Image
import streamlit as st

# src 디렉토리를 sys.path에 추가하여 패키지 임포트 보장
_src_dir = str(Path(__file__).resolve().parent.parent.parent)
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from gp_newspaper_ocr.models.schemas import PageLayoutResult, Article, Box, ContinuationInfo, Point
from gp_newspaper_ocr.config import (
    settings,
    VLM_MODEL_OPTIONS,
    VERIFIER_MODEL_OPTIONS,
    VLM_THINKING_LEVELS,
    VLM_MEDIA_RESOLUTIONS,
    REOCR_MODES,
    REOCR_MODEL_OPTIONS,
    EXAONE_REASONING_EFFORTS,
    SERVICE_TIER_OPTIONS,
)
from gp_newspaper_ocr.orchestrator.db import CheckpointDatabase, make_task_id, parse_path_hints
from gp_newspaper_ocr.orchestrator.scanner import (
    scan_and_analyze_directory,
    FolderScanSummary,
    ScannedFileInfo,
    compute_fast_file_hash,
)
from gp_newspaper_ocr.orchestrator.batch_runner import BatchOrchestrator
from gp_newspaper_ocr.orchestrator.continuity import (
    find_and_merge_continued_articles,
    make_continuity_link_key,
    suppress_continuity_link,
)
from gp_newspaper_ocr.orchestrator.auditor import audit_archive_issues
from gp_newspaper_ocr.engine.gemini_client import GeminiVisionEngine
from gp_newspaper_ocr.engine.prompts import SYSTEM_INSTRUCTION, USER_PROMPT_TEMPLATE
from gp_newspaper_ocr.extractor.image_utils import (
    render_layout_overlay,
    save_page_assets,
    save_page_text_assets,
    recrop_single_visual_asset,
    delete_single_visual_asset,
    _match_asset_stem,
    create_page_zip,
    format_article_txt,
    format_article_md,
    sanitize_filename,
)
from gp_newspaper_ocr.extractor.preprocessor import (
    preprocess_newspaper_page,
    preprocess_for_ocr_and_archive,
)
from gp_newspaper_ocr.extractor.hanja_utils import (
    annotate_page_hanja,
    annotate_article_hanja,
    annotate_hanja_with_hangul,
)
from gp_newspaper_ocr.ui.deep_zoom_viewer import render_deep_zoom_viewer
import base64
from gp_newspaper_ocr.importer.pdf_importer import (
    import_newspaper_document,
    extract_pdf_to_images,
    probe_pdf_page,
    extract_pdf_box_text,
    is_clean_extracted_text,
)
from gp_newspaper_ocr.exporter.cms_exporter import (
    generate_cms_article_payload,
    build_page_cms_payloads,
    export_dataset_cms_bundle,
    match_article_images,
    send_cms_webhook,
)
from gp_newspaper_ocr.exporter.ndsoft_exporter import (
    build_ndsoft_article_html,
    build_ndsoft_article_plain_text,
    build_ndsoft_single_article_zip,
    export_ndsoft_bundle,
)
from gp_newspaper_ocr.exporter.catalog import generate_archive_catalog
from gp_newspaper_ocr.exporter.static_site_generator import generate_static_archive_website
from gp_newspaper_ocr.search.search_engine import ArticleSearchEngine
from gp_newspaper_ocr.engine.local_layout import default_layout_model_path
from gp_newspaper_ocr.engine.local_llm import (
    check_local_llm_health,
    is_local_connection_error,
    is_local_model,
)
from gp_newspaper_ocr.engine.verifier import (
    AITextVerifier,
    OCRCorrectionItem,
    ArticleVerificationReport,
    VERIFIER_SYSTEM_PROMPT,
    is_exaone_model,
)
from gp_newspaper_ocr.analytics.wordcloud_generator import (
    COLOR_PALETTES,
    DEFAULT_KOREAN_NEWSPAPER_STOPWORDS,
    KIWI_AVAILABLE,
    WordCloudConfig,
    discover_korean_fonts,
    generate_wordcloud_from_config,
    load_archive_documents,
)
from gp_newspaper_ocr.ui.styles import SHADCN_CSS

# -----------------------------------------------------------------------------
# 1. 페이지 설정 및 shadcn/ui 스타일 주입
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="국립경국대학교 신문사 AI 디지털 아카이브 스튜디오",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(SHADCN_CSS, unsafe_allow_html=True)


@st.cache_data(ttl=5, show_spinner=False)
def _cached_local_llm_status(model_name: str, base_url: str) -> tuple:
    """로컬 LLM 상태를 5초간 캐시하여 UI 재렌더 지연을 방지합니다. (ok, model_present, loaded_context, summary)"""
    h = check_local_llm_health(model_name, base_url=base_url, timeout=2.0)
    return h.ok, h.model_present, h.loaded_context, h.summary


# Streamlit 버전 호환 반응형 이미지 렌더링 헬퍼 (deprecated 경고 제거)
def show_image(image: Any, caption: Optional[str] = None) -> None:
    try:
        st.image(image, caption=caption, width="stretch")
    except TypeError:
        st.image(image, caption=caption, use_container_width=True)


import zoneinfo
import datetime

KST = zoneinfo.ZoneInfo("Asia/Seoul")


def format_to_kst(iso_str: Optional[str]) -> str:
    """ISO8601 시각 문자열(UTC 또는 KST)을 파싱하여 한국 표준시(KST, UTC+9) 형식으로 변환합니다."""
    if not iso_str:
        return "-"
    try:
        dt = datetime.datetime.fromisoformat(iso_str)
        if dt.tzinfo is None:
            # 타임존 정보가 없을 경우 KST로 간주
            dt = dt.replace(tzinfo=KST)
        else:
            dt = dt.astimezone(KST)
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        # 파싱 불가 시 원본 앞부분 반환
        return iso_str[:19].replace("T", " ")


# -----------------------------------------------------------------------------
# 2. 전역 DB, 검색 엔진 및 고속 스캔 캐시
# -----------------------------------------------------------------------------
@st.cache_resource
def get_db() -> CheckpointDatabase:
    settings.ensure_directories()
    return CheckpointDatabase(settings.checkpoint_db_path)


@st.cache_resource
def get_search_engine() -> ArticleSearchEngine:
    settings.ensure_directories()
    return ArticleSearchEngine(settings.checkpoint_db_path)


@st.cache_data(max_entries=4, show_spinner=False)
def _load_emblem_base64(path_str: str) -> str:
    p = Path(path_str)
    if not p.exists():
        return ""
    return base64.b64encode(p.read_bytes()).decode("utf-8")


db = get_db()
search_engine = get_search_engine()


class _BackgroundBatchManager:
    """Streamlit UI 스레드를 블로킹하지 않고 백그라운드에서 배치를 실행/중단하는 스레드 안전 컨트롤러."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.is_running: bool = False
        self.orchestrator: Optional[BatchOrchestrator] = None
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.thread: Optional[threading.Thread] = None
        self.logs: List[str] = []
        self.progress: Tuple[int, int, str] = (0, 0, "")
        self.last_result: Optional[Dict[str, Any]] = None
        self.last_error: Optional[str] = None

    def append_log(self, msg: str) -> None:
        kst_now = datetime.datetime.now(KST).strftime("%H:%M:%S")
        with self._lock:
            self.logs.append(f"[{kst_now}] {msg}")
            if len(self.logs) > 80:
                self.logs = self.logs[-80:]

    def update_progress(self, done: int, total: int, desc: str) -> None:
        with self._lock:
            self.progress = (int(done), int(total), str(desc))

    def start(
        self,
        orchestrator: BatchOrchestrator,
        limit: Optional[int],
        auto_dedup: bool = True,
        auto_merge_continuity: bool = True,
    ) -> bool:
        with self._lock:
            if self.is_running:
                return False
            self.is_running = True
            self.orchestrator = orchestrator
            self.logs = []
            self.progress = (0, int(limit or 0), "배치 워커 초기화 중...")
            self.last_result = None
            self.last_error = None

        def _worker() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            with self._lock:
                self.loop = loop
            try:
                res = loop.run_until_complete(
                    orchestrator.run_batch(
                        limit=limit,
                        auto_dedup=auto_dedup,
                        auto_merge_continuity=auto_merge_continuity,
                    )
                )
                with self._lock:
                    self.last_result = res
            except Exception as err:
                with self._lock:
                    self.last_error = str(err)
                self.append_log(f"배치 오류 종료: {err}")
            finally:
                try:
                    loop.close()
                except Exception:
                    pass
                with self._lock:
                    self.loop = None
                    self.is_running = False

        t = threading.Thread(target=_worker, name="gp-batch-worker", daemon=True)
        with self._lock:
            self.thread = t
        t.start()
        return True

    def request_stop(self) -> bool:
        with self._lock:
            orch = self.orchestrator
            loop = self.loop
            running = self.is_running
        if not running or orch is None:
            return False
        try:
            if loop is not None and not loop.is_closed():
                loop.call_soon_threadsafe(orch.stop)
            else:
                orch.stop()
            self.append_log("⏹️ 사용자 요청으로 안전 중지(현재 페이지 저장 후 중단)를 신호했습니다.")
            return True
        except Exception:
            return False

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "is_running": self.is_running,
                "logs": list(self.logs[-16:]),
                "progress": self.progress,
                "last_result": dict(self.last_result) if isinstance(self.last_result, dict) else None,
                "last_error": self.last_error,
            }


@st.cache_resource
def get_batch_manager() -> _BackgroundBatchManager:
    return _BackgroundBatchManager()


batch_mgr = get_batch_manager()


def _render_text_diff_html(raw_text: str, verified_text: str) -> str:
    """1차 원본과 2차 교열본의 줄 단위 Diff를 HTML 이스케이프해 렌더링합니다."""
    raw_lines = (raw_text or "").splitlines()
    ver_lines = (verified_text or "").splitlines()
    rows: List[str] = []
    for line in difflib.ndiff(raw_lines, ver_lines):
        tag = line[:2]
        body = html.escape(line[2:])
        if tag == "- ":
            rows.append(f'<div style="background:#fef2f2; color:#991b1b; padding:2px 6px; border-radius:4px;">− {body}</div>')
        elif tag == "+ ":
            rows.append(f'<div style="background:#ecfdf5; color:#065f46; padding:2px 6px; border-radius:4px;">+ {body}</div>')
        elif tag == "? ":
            continue
        else:
            rows.append(f'<div style="color:#475569; padding:1px 6px;">&nbsp; {body}</div>')
    return (
        '<div style="font-family:monospace; font-size:0.82rem; max-height:280px; overflow-y:auto; '
        'border:1px solid #e2e8f0; border-radius:8px; padding:8px; background:#ffffff;">'
        + "".join(rows)
        + "</div>"
    )


def _find_visual_asset_preview_file(out_dir: Path, v_id: str, v_type: str, clean_date: str, p_num: int) -> Optional[Path]:
    safe_t = sanitize_filename(v_type)
    p_tag = f"p{p_num:02d}"
    vis_dir = out_dir / "visual_assets"
    cands = [
        vis_dir / f"{clean_date}_{p_tag}_{v_id}_{safe_t}.png",
        vis_dir / f"{clean_date}_{p_tag}_{v_id}_{safe_t}.jpg",
        vis_dir / f"{v_id}_{safe_t}.png",
        vis_dir / f"{v_id}_{safe_t}.jpg",
        vis_dir / f"{v_id}_{v_type}.png",
        vis_dir / f"{v_id}_{v_type}.jpg",
        out_dir / f"{v_id}.png",
        out_dir / f"{v_id}.jpg",
    ]
    for c in cands:
        if c.exists() and c.is_file():
            return c
    if vis_dir.is_dir():
        matches = sorted(
            p
            for p in vis_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            and _match_asset_stem(p.stem, v_id)
        )
        if matches:
            return matches[0]
    return None


@st.cache_data(ttl=120, show_spinner=False)
def _scan_dir_cached(target_dir_str: str) -> FolderScanSummary:
    return scan_and_analyze_directory(Path(target_dir_str), db=db)


def get_cached_scan(target_dir: Path, force_refresh: bool = False) -> FolderScanSummary:
    """data/input 디렉토리 파일 스캔 결과를 세션 및 전역 캐싱하여 고속 화면 전환을 보장합니다."""
    key = f"scan_res_{target_dir.resolve()}"
    if force_refresh:
        st.session_state.pop(key, None)
        _scan_dir_cached.clear()
    if key not in st.session_state:
        st.session_state[key] = _scan_dir_cached(str(target_dir.resolve()))
    return st.session_state[key]


def load_page_image_safe(
    file_path: Union[str, Path],
    page_num: Optional[int] = None,
    deskew_angle: float = 0.0,
) -> Image.Image:
    """PDF 또는 이미지 지면 파일을 안전하게 PIL Image로 로드합니다 (저장된 기울기 보정 각도 동기화 지원)."""
    p = Path(file_path)
    if not p.exists():
        return Image.new("RGB", (1200, 1600), (255, 255, 255))
    if p.suffix.lower() == ".pdf":
        from gp_newspaper_ocr.importer.pdf_importer import probe_pdf_page
        target_idx = (page_num - 1) if (page_num and page_num >= 1) else 0
        render_scale = max(1.0, float(settings.pdf_render_dpi) / 72.0)
        _, loaded = probe_pdf_page(p, page_idx=target_idx, scale=render_scale)
    else:
        with Image.open(p) as img:
            loaded = img.convert("RGB")

    if deskew_angle and abs(float(deskew_angle)) >= 0.1:
        from gp_newspaper_ocr.extractor.preprocessor import _estimate_border_fill_color
        fill_col = _estimate_border_fill_color(loaded)
        loaded = loaded.rotate(
            float(deskew_angle),
            resample=Image.Resampling.BICUBIC,
            expand=False,
            fillcolor=fill_col,
        )
    return loaded


@st.cache_data(ttl=120, show_spinner=False)
def _load_archive_docs_cached(dataset_dir_str: str, include_standalone: bool) -> List[Any]:
    return load_archive_documents(Path(dataset_dir_str), db=db, include_standalone=include_standalone)


# -----------------------------------------------------------------------------
# 3. 사이드바 브랜딩 및 시스템 관리
# -----------------------------------------------------------------------------
with st.sidebar:
    # 공식 로고 브랜딩
    logo_dir = Path("logo")
    logo_bi = logo_dir / "01 BI 기본형.jpg"
    logo_emblem = logo_dir / "언론사로고.jpg"
    if logo_bi.exists():
        show_image(str(logo_bi))
    elif logo_emblem.exists():
        st.image(str(logo_emblem), width=180)

    st.markdown(
        '<div class="sidebar-brand-box">'
        '<div class="sidebar-brand-title">국립경국대학교 신문사</div>'
        '<div class="sidebar-brand-sub">AI 디지털 아카이브 스튜디오</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    curr_gemini_key = st.session_state.get("custom_gemini_api_key", settings.gemini_api_key)
    curr_exaone_key = st.session_state.get("custom_exaone_api_key", settings.exaone_api_key)
    curr_model = st.session_state.get("custom_model", settings.default_model)
    curr_verifier_model = st.session_state.get("custom_verifier_model", settings.verifier_model)
    curr_thinking_level = st.session_state.get("custom_thinking_level", settings.vlm_thinking_level)
    curr_media_resolution = st.session_state.get("custom_media_resolution", settings.vlm_media_resolution)
    curr_service_tier = st.session_state.get("custom_service_tier", settings.service_tier)
    curr_reocr_mode = st.session_state.get("custom_reocr_mode", settings.reocr_mode)
    curr_reocr_model = st.session_state.get("custom_reocr_model", settings.reocr_model)
    curr_exaone_effort = st.session_state.get("custom_exaone_effort", settings.exaone_reasoning_effort)
    curr_local_layout_hint = bool(
        st.session_state.get("custom_local_layout_hint", settings.enable_local_layout_hint)
    )
    if "custom_workers" not in st.session_state:
        st.session_state["custom_workers"] = settings.max_concurrent_workers
    curr_workers = int(st.session_state["custom_workers"])
    curr_padding_ratio = float(st.session_state.get("custom_padding_ratio", settings.padding_ratio))
    curr_max_retries = int(st.session_state.get("custom_max_retries", settings.max_retries))
    curr_price_in = float(st.session_state.get("custom_price_input_per_1m", settings.price_input_per_1m))
    curr_price_out = float(st.session_state.get("custom_price_output_per_1m", settings.price_output_per_1m))
    curr_custom_sys_prompt = st.session_state.get("custom_system_instruction", "") or None
    curr_custom_ver_prompt = st.session_state.get("custom_verifier_prompt", "") or None

    has_key = bool(curr_gemini_key)
    has_exaone_key = bool(curr_exaone_key)
    verifier_uses_exaone = is_exaone_model(curr_verifier_model)

    if curr_model.startswith("mock"):
        gemini_badge_html = '<span class="shadcn-badge badge-secondary">🧪 Mock</span>'
    elif has_key:
        gemini_badge_html = '<span class="shadcn-badge badge-success">🟢 연결됨</span>'
    else:
        gemini_badge_html = '<span class="shadcn-badge badge-warning">⚠️ 키 미설정</span>'

    exaone_badge_html = ""
    if is_local_model(curr_verifier_model):
        l_ok, l_present, l_ctx, l_summary = _cached_local_llm_status(
            curr_verifier_model, settings.local_llm_base_url
        )
        if l_ok and l_present:
            exaone_badge_html = (
                f'<div style="margin-top:6px;"><span class="shadcn-badge badge-sky">'
                f"🖥️ 로컬 GPU 연결 ({l_summary})</span></div>"
            )
        else:
            fb_note = (settings.verifier_fallback_model or "").strip() or "없음"
            exaone_badge_html = (
                f'<div style="margin-top:6px;"><span class="shadcn-badge badge-warning">'
                f"⚠️ 로컬 LLM 사용 불가 · 폴백: {fb_note}</span></div>"
            )
    elif verifier_uses_exaone:
        if has_exaone_key:
            exaone_badge_html = f'<div style="margin-top:6px;"><span class="shadcn-badge badge-sky">🟢 K-EXAONE 2.5 연결 (effort: {curr_exaone_effort})</span></div>'
        else:
            exaone_badge_html = '<div style="margin-top:6px;"><span class="shadcn-badge badge-warning">⚠️ EXAONE 키 필요 (docs.exaone.ai)</span></div>'
        if str(curr_exaone_effort).strip().lower() != "low":
            exaone_badge_html += (
                f'<div style="margin-top:4px;"><span class="shadcn-badge badge-warning">'
                f"⚠️ EXAONE '{curr_exaone_effort}' 매우 느림 (low 권장)</span></div>"
            )

    if curr_local_layout_hint and default_layout_model_path().exists():
        exaone_badge_html += (
            '<div style="margin-top:4px;"><span class="shadcn-badge badge-secondary">'
            '🧩 GPU 레이아웃 힌트 ON</span></div>'
        )

    st.markdown(
        f"""
        <div class="sidebar-section-card">
            <div class="sidebar-section-title">
                <span>🤖 AI 엔진 구성</span>
                {gemini_badge_html}
            </div>
            <div class="sidebar-kv-row">
                <span class="sidebar-kv-label">1차 비전</span>
                <span class="sidebar-kv-val">{curr_model}</span>
            </div>
            <div class="sidebar-kv-row">
                <span class="sidebar-kv-label">2차 교열</span>
                <span class="sidebar-kv-val">{curr_verifier_model}</span>
            </div>
            <div class="sidebar-kv-row">
                <span class="sidebar-kv-label">해상도/보정</span>
                <span class="sidebar-kv-val">{curr_media_resolution} · {curr_reocr_mode}</span>
            </div>
            <div class="sidebar-kv-row">
                <span class="sidebar-kv-label">병렬 워커</span>
                <span class="sidebar-kv-val">{curr_workers} threads</span>
            </div>
            {exaone_badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    stats = db.get_stats()
    st.markdown(
        f"""
        <div class="sidebar-section-card">
            <div class="sidebar-section-title">
                <span>📊 작업 큐 현황</span>
                <span class="shadcn-badge badge-outline">{stats['total']:,}장</span>
            </div>
            <div class="sidebar-stat-grid">
                <div class="sidebar-stat-item">
                    <div class="sidebar-stat-label">완료</div>
                    <div class="sidebar-stat-num" style="color:#047857;">{stats['completed']:,}</div>
                </div>
                <div class="sidebar-stat-item">
                    <div class="sidebar-stat-label">대기</div>
                    <div class="sidebar-stat-num" style="color:#b45309;">{stats['pending']:,}</div>
                </div>
                <div class="sidebar-stat-item">
                    <div class="sidebar-stat-label">검수대기</div>
                    <div class="sidebar-stat-num" style="color:#0369a1;">{stats.get('needs_review', 0):,}</div>
                </div>
                <div class="sidebar-stat-item">
                    <div class="sidebar-stat-label">실패</div>
                    <div class="sidebar-stat-num" style="color:#b91c1c;">{stats['failed']:,}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # API 토큰 사용량 & 비용 추정 카드
    usage_sum = db.get_usage_summary()
    cost_est = db.estimate_usage_cost(curr_price_in, curr_price_out, usage_summary=usage_sum)
    tot_tokens = usage_sum.get("total_tokens", 0)
    if tot_tokens > 0:
        avg_t_page = usage_sum.get("avg_total_tokens_per_page", 0)
        cost_row_html = ""
        if cost_est["total_cost_usd"] > 0:
            cost_row_html = (
                f'<div class="sidebar-kv-row">'
                f'<span class="sidebar-kv-label">추정 비용</span>'
                f'<span class="sidebar-kv-val" style="color:#0369a1;">${cost_est["total_cost_usd"]:.4f} USD</span>'
                f'</div>'
            )
        free_row_html = ""
        if cost_est["free_tokens"] > 0:
            free_row_html = (
                f'<div class="sidebar-kv-row">'
                f'<span class="sidebar-kv-label">무료(로컬/EXAONE/Mock)</span>'
                f'<span class="sidebar-kv-val">{cost_est["free_tokens"]:,} tok</span>'
                f'</div>'
            )
        st.markdown(
            f"""
            <div class="sidebar-section-card">
                <div class="sidebar-section-title">
                    <span>🪙 누적 API 토큰</span>
                    <span class="shadcn-badge badge-sky">{avg_t_page:.0f}/면</span>
                </div>
                <div class="sidebar-kv-row">
                    <span class="sidebar-kv-label">총합</span>
                    <span class="sidebar-kv-val">{tot_tokens:,}</span>
                </div>
                <div class="sidebar-kv-row">
                    <span class="sidebar-kv-label">입력 / 출력</span>
                    <span class="sidebar-kv-val">{usage_sum.get('prompt_tokens', 0):,} / {usage_sum.get('output_tokens', 0):,}</span>
                </div>
                {free_row_html}
                {cost_row_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    if st.button("📊 전체 기사 CSV 내보내기", width='stretch'):
        csv_p, _ = generate_archive_catalog(settings.dataset_output_dir)
        st.success(f"CSV 파일이 안전하게 생성되었어요: `{csv_p.name}`")

    # 공식 로고 모음
    with st.expander("🏛️ 국립경국대학교 신문사 로고 자산 (7종)"):
        logo_files = sorted(list(logo_dir.glob("*.jpg")))
        for lf in logo_files:
            st.caption(lf.name)
            show_image(str(lf))

    # 환경 설정 모달 대신 사이드바 설정 영역
    with st.expander("⚙️ 시스템 엔진 & 프롬프트 설정"):
        with st.form("sidebar_settings_form"):
            gemini_key = st.text_input(
                "Gemini API Key",
                value=curr_gemini_key,
                type="password",
                help="Google AI Studio에서 발급받은 API 키를 입력하세요.",
            )
            exaone_key = st.text_input(
                "K-EXAONE 2.5 API Key (무료 · docs.exaone.ai)",
                value=curr_exaone_key,
                type="password",
                help="LG AI연구원 EXAONE API Platform(docs.exaone.ai)에서 무료로 발급받은 API 키를 입력하세요. 2차 교열 모델로 k-exaone_v2.5 선택 시 사용됩니다.",
            )

            model_options = list(VLM_MODEL_OPTIONS)
            if curr_model not in model_options:
                model_options.insert(0, curr_model)
            ocr_idx = model_options.index(curr_model)
            model_choice = st.selectbox(
                "1. OCR/VLM 메인 모델 (최신 Gemini 4 기본)",
                options=model_options,
                index=ocr_idx,
            )

            verifier_options = list(VERIFIER_MODEL_OPTIONS)
            if curr_verifier_model not in verifier_options:
                verifier_options.insert(0, curr_verifier_model)
            ver_idx = verifier_options.index(curr_verifier_model)
            verifier_choice = st.selectbox(
                "2. 2차 일반 텍스트 교열 모델 (로컬 Gemma 4 기본 · K-EXAONE 지원)",
                options=verifier_options,
                index=ver_idx,
            )

            t_c1, t_c2 = st.columns(2)
            with t_c1:
                res_opts = list(VLM_MEDIA_RESOLUTIONS)
                res_idx = res_opts.index(curr_media_resolution) if curr_media_resolution in res_opts else res_opts.index("high")
                media_res_choice = st.selectbox("VLM 이미지 해상도", options=res_opts, index=res_idx)
            with t_c2:
                think_opts = list(VLM_THINKING_LEVELS)
                think_idx = think_opts.index(curr_thinking_level) if curr_thinking_level in think_opts else think_opts.index("medium")
                thinking_choice = st.selectbox("Gemini 추론 강도", options=think_opts, index=think_idx)

            r_c1, r_c2 = st.columns(2)
            with r_c1:
                reocr_opts = list(REOCR_MODES)
                reocr_idx = reocr_opts.index(curr_reocr_mode) if curr_reocr_mode in reocr_opts else 0
                reocr_choice = st.selectbox("1.5차 크롭 재독해", options=reocr_opts, index=reocr_idx)
            with r_c2:
                reocr_model_opts = list(REOCR_MODEL_OPTIONS)
                if curr_reocr_model not in reocr_model_opts:
                    reocr_model_opts.insert(0, curr_reocr_model)
                reocr_m_idx = reocr_model_opts.index(curr_reocr_model)
                reocr_model_choice = st.selectbox(
                    "1.5차 재독해 모델 (3.8 Flash 기본)",
                    options=reocr_model_opts,
                    index=reocr_m_idx,
                )

            ex_eff_opts = list(EXAONE_REASONING_EFFORTS)
            ex_eff_idx = ex_eff_opts.index(curr_exaone_effort) if curr_exaone_effort in ex_eff_opts else 0
            exaone_effort_choice = st.selectbox(
                "EXAONE 추론 강도",
                options=ex_eff_opts,
                index=ex_eff_idx,
                help="신문 일괄 교열은 'low' 강력 권장 (high/max는 기사당 3~8분 소요되어 타임아웃 위험 높음)",
            )

            tier_opts = list(SERVICE_TIER_OPTIONS)
            tier_idx = tier_opts.index(curr_service_tier) if curr_service_tier in tier_opts else 0
            service_tier_choice = st.selectbox(
                "Gemini 서비스 티어 (과금 모드)",
                options=tier_opts,
                index=tier_idx,
                help="flex: 50% 할인 모드 (대기 시간 약간 발생 가능, 대량 배치에 최적) | standard: 표준 즉시 처리 | priority: 우선 처리",
            )

            workers = st.slider(
                "배치 동시 작업자 수",
                min_value=1,
                max_value=10,
                value=curr_workers,
            )
            local_layout_hint_choice = st.checkbox(
                "로컬 GPU 레이아웃 사전 검출 힌트 (DocLayout-YOLO)",
                value=curr_local_layout_hint,
                help="VLM Stage-1 전에 로컬 GPU(DirectML)로 0.1초 내에 사진·표·캡션 영역을 미리 검출해 누락과 캡션 침범을 줄입니다.",
            )
            pad_ratio = st.slider("바운딩 박스 안전 여백 %", min_value=0.0, max_value=0.05, value=curr_padding_ratio, step=0.005)
            retries = st.number_input("최대 재시도 횟수", min_value=1, max_value=5, value=curr_max_retries)

            pr_c1, pr_c2 = st.columns(2)
            with pr_c1:
                price_in_val = st.number_input(
                    "입력 단가 ($/1M tok)",
                    min_value=0.0,
                    max_value=100.0,
                    value=curr_price_in,
                    step=0.05,
                    format="%.4f",
                )
            with pr_c2:
                price_out_val = st.number_input(
                    "출력 단가 ($/1M tok)",
                    min_value=0.0,
                    max_value=200.0,
                    value=curr_price_out,
                    step=0.1,
                    format="%.4f",
                )

            custom_sys_prompt_input = st.text_area(
                "커스텀 1차 VLM 시스템 프롬프트 (비우면 기본값 사용)",
                value=curr_custom_sys_prompt or "",
                height=90,
                placeholder="기본 SYSTEM_INSTRUCTION을 덮어쓸 지침이 있을 때만 입력하세요...",
            )
            custom_ver_prompt_input = st.text_area(
                "커스텀 2차 AI 교열 프롬프트 (비우면 기본값 사용)",
                value=curr_custom_ver_prompt or "",
                height=90,
                placeholder="기본 VERIFIER_SYSTEM_PROMPT를 덮어쓸 지침이 있을 때만 입력하세요...",
            )

            submitted = st.form_submit_button("설정 저장 및 적용", width='stretch')
            if submitted:
                settings.gemini_api_key = gemini_key
                settings.exaone_api_key = exaone_key
                settings.default_model = model_choice
                settings.verifier_model = verifier_choice
                settings.vlm_media_resolution = media_res_choice
                settings.vlm_thinking_level = thinking_choice
                settings.reocr_mode = reocr_choice
                settings.reocr_model = reocr_model_choice
                settings.exaone_reasoning_effort = exaone_effort_choice
                settings.service_tier = service_tier_choice
                settings.max_concurrent_workers = workers
                settings.padding_ratio = pad_ratio
                settings.max_retries = int(retries)
                settings.price_input_per_1m = float(price_in_val)
                settings.price_output_per_1m = float(price_out_val)
                settings.enable_local_layout_hint = bool(local_layout_hint_choice)

                st.session_state["custom_gemini_api_key"] = gemini_key
                st.session_state["custom_exaone_api_key"] = exaone_key
                st.session_state["custom_model"] = model_choice
                st.session_state["custom_verifier_model"] = verifier_choice
                st.session_state["custom_media_resolution"] = media_res_choice
                st.session_state["custom_thinking_level"] = thinking_choice
                st.session_state["custom_reocr_mode"] = reocr_choice
                st.session_state["custom_reocr_model"] = reocr_model_choice
                st.session_state["custom_exaone_effort"] = exaone_effort_choice
                st.session_state["custom_service_tier"] = service_tier_choice
                st.session_state["custom_workers"] = workers
                st.session_state["custom_local_layout_hint"] = bool(local_layout_hint_choice)
                st.session_state["custom_padding_ratio"] = pad_ratio
                st.session_state["custom_max_retries"] = int(retries)
                st.session_state["custom_price_input_per_1m"] = float(price_in_val)
                st.session_state["custom_price_output_per_1m"] = float(price_out_val)
                st.session_state["custom_system_instruction"] = custom_sys_prompt_input.strip()
                st.session_state["custom_verifier_prompt"] = custom_ver_prompt_input.strip()

                env_file = Path(".env")
                managed_kv = {
                    "GEMINI_API_KEY": gemini_key,
                    "DEFAULT_MODEL": model_choice,
                    "VERIFIER_MODEL": verifier_choice,
                    "EXAONE_API_KEY": exaone_key,
                    "EXAONE_BASE_URL": settings.exaone_base_url,
                    "EXAONE_REASONING_EFFORT": exaone_effort_choice,
                    "VLM_THINKING_LEVEL": thinking_choice,
                    "VLM_MEDIA_RESOLUTION": media_res_choice,
                    "SERVICE_TIER": service_tier_choice,
                    "REOCR_MODE": reocr_choice,
                    "REOCR_MODEL": reocr_model_choice,
                    "DATASET_INPUT_DIR": str(settings.dataset_input_dir),
                    "DATASET_OUTPUT_DIR": str(settings.dataset_output_dir),
                    "CHECKPOINT_DB_PATH": str(settings.checkpoint_db_path),
                    "MAX_CONCURRENT_WORKERS": str(workers),
                    "PADDING_RATIO": str(pad_ratio),
                    "MAX_RETRIES": str(int(retries)),
                    "PDF_RENDER_DPI": str(settings.pdf_render_dpi),
                    "VERIFIER_PAGE_TIMEOUT_SEC": str(settings.verifier_page_timeout_sec),
                    "EXAONE_READ_TIMEOUT_SEC": str(settings.exaone_read_timeout_sec),
                    "ENABLE_AI_VERIFICATION": str(settings.enable_ai_verification).lower(),
                    "UI_IMMEDIATE_MAX_PAGES": str(settings.ui_immediate_max_pages),
                    "PRICE_INPUT_PER_1M": str(float(price_in_val)),
                    "PRICE_OUTPUT_PER_1M": str(float(price_out_val)),
                    "MEDIA_CDN_BASE_URL": settings.media_cdn_base_url,
                    "ENABLE_LOCAL_LAYOUT_HINT": str(bool(local_layout_hint_choice)).lower(),
                }
                # 기존 .env의 주석·빈 줄 및 사용자 커스텀 키를 보존하면서 관리 키만 인플레이스 갱신 (개행 인젝션 방어)
                sanitized_kv = {
                    k: str(v).replace("\r", " ").replace("\n", " ")
                    for k, v in managed_kv.items()
                }
                out_lines: List[str] = []
                written_keys: set[str] = set()
                if env_file.exists():
                    for line in env_file.read_text(encoding="utf-8").splitlines():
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

                with open(env_file, "w", encoding="utf-8") as f:
                    f.write("\n".join(out_lines) + "\n")
                st.success("설정이 저장되었습니다!")
                st.rerun()


# -----------------------------------------------------------------------------
# 4. 통합 스튜디오 상단 헤더 & 실시간 AI 운영 KPI 바
# -----------------------------------------------------------------------------
emblem_path = Path("logo/언론사로고.jpg")
if not emblem_path.exists():
    emblem_path = Path("logo/신문사_필봉.jpg")

emblem_html = ""
if emblem_path.exists():
    try:
        b64_str = _load_emblem_base64(str(emblem_path))
        if b64_str:
            emblem_html = f'<img src="data:image/jpeg;base64,{b64_str}" class="logo-emblem-img" alt="국립경국대학교 신문사 로고" />'
    except Exception:
        pass

tot_pages = stats["total"]
comp_pages = stats["completed"]
needs_rev_pages = stats.get("needs_review", 0)
comp_pct = (comp_pages / tot_pages * 100) if tot_pages > 0 else 0.0

usage_data = usage_sum
top_cost_est = cost_est
tot_tokens_cnt = usage_data.get("total_tokens", 0)
avg_tokens_cnt = usage_data.get("avg_total_tokens_per_page", 0)
token_kpi_sub = f"지면당 평균 {avg_tokens_cnt:.0f} 토큰"
if top_cost_est["total_cost_usd"] > 0:
    token_kpi_sub += f" · ${top_cost_est['total_cost_usd']:.4f}"

is_mock_active = curr_model.startswith("mock") or not bool(curr_gemini_key)
ver_free_tag = " (무료)" if is_exaone_model(curr_verifier_model) else ""
mode_badge = (
    '<span class="shadcn-badge badge-secondary">🧪 Mock 시뮬레이션</span>'
    if is_mock_active
    else f'<span class="shadcn-badge badge-blue">OCR: {curr_model}</span> <span class="shadcn-badge badge-sky">2차 교열: {curr_verifier_model}{ver_free_tag}</span>'
)

st.markdown(
    f"""
    <div class="studio-top-bar">
        <div class="studio-brand-row">
            <div class="logo-brand-header">
                {emblem_html}
                <div>
                    <h1 class="shadcn-hero-title">국립경국대학교 신문사 AI 디지털 아카이브 스튜디오</h1>
                    <div class="shadcn-hero-desc">
                        {curr_model} 비전 레이아웃 파싱 · {curr_verifier_model} 오독 자동 교열 · 한자-한글 병기 · 10배 딥 줌 검수
                    </div>
                </div>
            </div>
            <div class="studio-engine-pills">
                <span class="ai-status-pulse"></span>
                {mode_badge}
                <span class="shadcn-badge badge-outline">해상도 {curr_media_resolution}</span>
                <span class="shadcn-badge badge-outline">크롭 재독해 {curr_reocr_mode}</span>
                <span class="shadcn-badge badge-outline">워커 {curr_workers}개</span>
            </div>
        </div>
        <div class="ai-kpi-grid">
            <div class="ai-kpi-card">
                <div class="ai-kpi-label">총 아카이브 지면</div>
                <div class="ai-kpi-value">{tot_pages:,} <span style="font-size:0.82rem; font-weight:500; color:#71717a;">장</span></div>
                <div class="ai-kpi-sub">수집 및 등록된 전체 지면</div>
            </div>
            <div class="ai-kpi-card">
                <div class="ai-kpi-label">AI 처리 완료율</div>
                <div class="ai-kpi-value" style="color:#047857;">{comp_pct:.1f}%</div>
                <div class="ai-kpi-sub">{comp_pages:,} / {tot_pages:,} 장 구조화 완료</div>
            </div>
            <div class="ai-kpi-card">
                <div class="ai-kpi-label">AI 검수 대기 (Review)</div>
                <div class="ai-kpi-value" style="color:{'#b45309' if needs_rev_pages > 0 else '#71717a'};">{needs_rev_pages:,} <span style="font-size:0.82rem; font-weight:500;">장</span></div>
                <div class="ai-kpi-sub">숫자·길이·판독불가 가드레일</div>
            </div>
            <div class="ai-kpi-card">
                <div class="ai-kpi-label">누적 API 토큰 소비</div>
                <div class="ai-kpi-value" style="color:#0369a1;">{tot_tokens_cnt:,}</div>
                <div class="ai-kpi-sub">{token_kpi_sub}</div>
            </div>
        </div>
        <div class="studio-pipeline-strip">
            <div style="display:flex; align-items:center; flex-wrap:wrap; gap:6px;">
                <span style="font-weight:600; color:#18181b;">⚡ 무인 자동화 파이프라인:</span>
                <span class="shadcn-badge badge-success">✓ 중복 지면 필터링</span>
                <span class="shadcn-badge badge-success">✓ 적응형 크롭 재독해</span>
                <span class="shadcn-badge badge-success">✓ 숫자·길이 가드레일</span>
                <span class="shadcn-badge badge-success">✓ 연계 기사 병합</span>
                <span class="shadcn-badge badge-sky">🈳 한자 독음 병기</span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# 5. 직관적인 5대 워크플로우 탭 구성 (수집 ➔ 실행 ➔ 검수 ➔ 분석·배포 ➔ 관리)
# -----------------------------------------------------------------------------
tab_ingest, tab_batch, tab_qa, tab_dist, tab_manage = st.tabs([
    "📥 지면 수집 · 자동 감지",
    "⚡ AI 배치 분석 · 모니터",
    "🔎 AI 교열 · 10배 정밀 검수",
    "🌐 검색 · 분석 · 배포",
    "🛠️ 데이터 관리 · 초기화",
])


# =============================================================================
# TAB 1: 지면 수집 & 자동 감지 (Ingestion & Auto-detect)
# =============================================================================
with tab_ingest:
    st.markdown("#### 📥 신문 지면 수집, data/input 자동 감지 및 중복 필터링")
    st.markdown(
        '<div class="workflow-nav-desc">'
        '<code>data/input</code> 디렉토리에 배치된 호수별 신문 파일들을 자동으로 스캔하여, '
        '신규 지면을 원클릭으로 등록하고 중복 파일을 지능적으로 걸러냅니다.'
        '</div>',
        unsafe_allow_html=True,
    )

    # 1. data/input 실시간 자동 감지 카드
    scan_summary = get_cached_scan(settings.dataset_input_dir)

    st.markdown(
        f"""
        <div class="autodetect-card">
            <div class="autodetect-header">
                <div class="autodetect-title">
                    <span>📁 data/input 실시간 자동 감지 & 중복 진단</span>
                    <span style="font-size:0.8rem; font-weight:400; color:#64748b;">({settings.dataset_input_dir.resolve()})</span>
                </div>
                <div>
                    <span class="autodetect-pill new">🆕 신규 미등록: {scan_summary.new_files_count}건</span>
                    <span class="autodetect-pill dup">🔁 중복 파일: {scan_summary.duplicate_files_count}건</span>
                    <span class="autodetect-pill ok">✅ DB 등록됨: {scan_summary.registered_files_count}건</span>
                </div>
            </div>
            <div style="font-size:0.88rem; color:#475569; margin-bottom:14px;">
                총 <b>{scan_summary.total_files_count:,}개</b>의 문서 파일 ({scan_summary.total_size_mb:.1f} MB)이 감지되었습니다.
                중복 파일은 등록 시점에 자동으로 차단되며, PDF는 각 면별 고해상도 이미지로 변환되어 등록됩니다.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 신규 지면 자동 등록 토글 (Auto-Ingestion)
    auto_sync_col1, auto_sync_col2 = st.columns([2, 1])
    with auto_sync_col1:
        auto_sync = st.checkbox(
            "⚡ 감지된 신규 지면 자동 등록 (Auto-Sync: 중복 자동 제외 후 즉시 큐 등록)",
            value=False,
            help="체크 시 새로 감지된 파일 중 중복이 아닌 지면을 자동으로 배치 대기 큐에 등록합니다.",
        )
    with auto_sync_col2:
        if auto_sync and scan_summary.new_files_count > 0:
            new_paths = [Path(f.file_path) for f in scan_summary.new_files]
            reg_n = db.register_files(new_paths, auto_dedup=True)
            get_cached_scan(settings.dataset_input_dir, force_refresh=True)
            st.toast(f"⚡ 신규 지면 {reg_n}건이 자동으로 큐에 등록되었습니다!")
            st.rerun()

    # 원클릭 액션 버튼 바
    act_c1, act_c2, act_c3 = st.columns([1.5, 1.2, 1])

    with act_c1:
        if st.button("📥 신규 지면 일괄 등록하기", type="primary", width='stretch', key="btn_register_new_files"):
            if not scan_summary.new_files:
                st.info("등록할 새로운 신규 지면 파일이 없어요. 모두 등록되었거나 이미 처리된 파일이에요.")
            else:
                paths_to_register = [Path(f.file_path) for f in scan_summary.new_files]
                registered_n = db.register_files(paths_to_register, auto_dedup=True)
                get_cached_scan(settings.dataset_input_dir, force_refresh=True)
                st.toast(f"신규 지면 {registered_n}건이 안전하게 등록되었습니다!", icon="📥")
                st.rerun()

    with act_c2:
        if st.button("🧹 중복 큐 정리하기", width='stretch', key="btn_run_dedup"):
            dedup_res = db.deduplicate_tasks()
            del_cnt = dedup_res.get("deleted_count", 0)
            get_cached_scan(settings.dataset_input_dir, force_refresh=True)
            if del_cnt > 0:
                st.toast(f"대기 큐에 있던 중복 작업 {del_cnt}건이 정리되었습니다.", icon="🧹")
            else:
                st.toast("현재 정리할 중복 대기 작업이 없습니다.", icon="ℹ️")
            st.rerun()

    with act_c3:
        if st.button("🔄 폴더 다시 스캔하기", width='stretch', key="btn_refresh_scan"):
            get_cached_scan(settings.dataset_input_dir, force_refresh=True)
            st.toast("폴더 스캔 결과가 최신 상태로 갱신되었습니다.", icon="🔄")
            st.rerun()

    # 감지된 파일 상세 내역 (아코디언)
    with st.expander(f"📋 감지된 지면 파일 상세 목록 ({scan_summary.total_files_count}건 보기)", expanded=False):
        all_scanned_items = scan_summary.new_files + scan_summary.duplicate_files + scan_summary.registered_files
        if not all_scanned_items:
            st.info("폴더 내에 인식 가능한 신문 문서(.jpg, .png, .pdf 등)가 없습니다.")
        else:
            table_rows = []
            for it in all_scanned_items[:60]:
                st_badge = "🆕 신규 미등록" if it.status == "new" else ("🔁 중복 파일" if it.status == "duplicate" else "✅ DB 등록됨")
                h_page = getattr(it.hints, "page_num", None) if not isinstance(it.hints, dict) else it.hints.get("page_num")
                h_date = getattr(it.hints, "issue_date", None) if not isinstance(it.hints, dict) else it.hints.get("issue_date")
                table_rows.append({
                    "상태": st_badge,
                    "파일명": it.file_name,
                    "폴더": it.parent_folder,
                    "용량": f"{it.file_size_mb:.2f} MB",
                    "예상 면수": f"{h_page}면" if h_page else "-",
                    "예상 발행일": h_date or "-",
                    "비고": it.duplicate_reason or "-",
                })
            st.dataframe(table_rows, width='stretch')
            if len(all_scanned_items) > 60:
                st.caption(f"... 외 {len(all_scanned_items) - 60}개 파일 생략됨")

    st.markdown("---")

    # 2. 직접 업로드 및 수동 경로 지정 옵션 (탭 분할)
    st.markdown("##### 📁 추가 수집 방식 (직접 파일 업로드 또는 로컬 폴더 지정)")
    ingest_sub1, ingest_sub2 = st.tabs([
        "📤 직접 파일 업로드 (PDF / 고해상도 이미지)",
        "📂 다른 로컬 폴더 경로 수집 (sample/호수 폴더)",
    ])

    # 직접 업로드 서브탭
    with ingest_sub1:
        st.markdown("브라우저에서 직접 신문 문서나 면별 PDF/이미지를 드래그 & 드롭하여 추가합니다.")
        uploaded_files = st.file_uploader(
            "신문 문서 선택 (PDF, JPG, PNG, TIF 다중 선택 가능)",
            type=["pdf", "jpg", "jpeg", "png", "tif", "tiff"],
            accept_multiple_files=True,
            key="direct_file_uploader",
        )

        if uploaded_files:
            st.markdown(f"**선택된 문서: {len(uploaded_files)}개**")
            up_c1, up_c2, up_c3 = st.columns(3)
            with up_c1:
                use_preproc = st.checkbox("🔍 지면 대비/노이즈 전처리 적용", value=True, key="up_preproc")
            with up_c2:
                up_ai_verify = st.checkbox("🤖 AI 오독·오탈자 자동 교열 적용", value=True, key="up_verify")
            with up_c3:
                use_mock_flag = st.checkbox("🧪 Mock 모드", value=is_mock_active, key="up_mock")

            up_btn1, up_btn2 = st.columns(2)
            with up_btn1:
                if st.button("🚀 선택한 모든 파일 즉시 AI 분석 & 자산 분리", type="primary", width='stretch', key="btn_run_direct"):
                    import shutil
                    import pypdfium2 as pdfium

                    target_model = "mock" if use_mock_flag else curr_model
                    target_verifier_model = "mock" if use_mock_flag else curr_verifier_model

                    temp_extract_dir = settings.dataset_input_dir / "uploaded_temp"
                    temp_extract_dir.mkdir(parents=True, exist_ok=True)
                    staging_paths: List[Path] = []
                    estimated_pages = 0

                    with st.spinner("업로드 문서 분량 확인 중..."):
                        for ufile in uploaded_files:
                            safe_u_name = Path(ufile.name).name
                            dest_path = temp_extract_dir / safe_u_name
                            with open(dest_path, "wb") as f:
                                f.write(ufile.getbuffer())
                            staging_paths.append(dest_path)
                            if dest_path.suffix.lower() == ".pdf":
                                try:
                                    with pdfium.PdfDocument(str(dest_path)) as _pdoc:
                                        estimated_pages += max(1, len(_pdoc))
                                except Exception:
                                    estimated_pages += 1
                            else:
                                estimated_pages += 1

                    if estimated_pages > settings.ui_immediate_max_pages:
                        shutil.rmtree(temp_extract_dir, ignore_errors=True)
                        st.warning(
                            f"⚠️ 즉시 분석 상한({settings.ui_immediate_max_pages}면)을 초과했습니다(현재 {estimated_pages}면). "
                            "오른쪽 **[📥 data/input 폴더에 저장 및 배치 큐 등록]** 버튼을 눌러 대량 배치 큐로 처리해 주세요."
                        )
                    else:
                        engine = GeminiVisionEngine(
                            api_key="MOCK" if use_mock_flag else curr_gemini_key,
                            model_name=target_model,
                            mock_mode=use_mock_flag,
                            thinking_level=curr_thinking_level,
                            media_resolution=curr_media_resolution,
                            service_tier=curr_service_tier,
                            reocr_model=curr_reocr_model,
                            enable_local_layout_hint=curr_local_layout_hint,
                        )
                        verifier = AITextVerifier(
                            api_key="MOCK" if use_mock_flag else curr_gemini_key,
                            model_name=target_verifier_model,
                            mock_mode=use_mock_flag or target_verifier_model.startswith("mock"),
                            exaone_api_key=curr_exaone_key,
                            exaone_base_url=settings.exaone_base_url,
                            exaone_reasoning_effort=curr_exaone_effort,
                            custom_system_prompt=curr_custom_ver_prompt,
                        )

                        direct_out_input_dir = settings.dataset_input_dir / "direct_uploads"
                        direct_out_input_dir.mkdir(parents=True, exist_ok=True)
                        direct_tasks: List[Dict[str, Any]] = []
                        render_scale = max(1.0, float(settings.pdf_render_dpi) / 72.0)

                        with st.spinner("문서 변환 및 지면 준비 중..."):
                            for src_p in staging_paths:
                                if src_p.suffix.lower() == ".pdf":
                                    # PDF 원본을 보관해 디지털 텍스트·임베드 이미지 직접 추출에 활용
                                    stored_pdf = direct_out_input_dir / src_p.name
                                    shutil.copy2(src_p, stored_pdf)
                                    with pdfium.PdfDocument(str(stored_pdf)) as _pdoc:
                                        n_pdf_pages = len(_pdoc)
                                    for p_idx in range(n_pdf_pages):
                                        direct_tasks.append({
                                            "label": f"{stored_pdf.name} (p.{p_idx + 1})",
                                            "reg_path": stored_pdf,
                                            "is_pdf": True,
                                            "pdf_idx": p_idx,
                                            "page_num_hint": p_idx + 1 if n_pdf_pages > 1 else None,
                                        })
                                else:
                                    extracted = import_newspaper_document(src_p, direct_out_input_dir)
                                    for ex_p in extracted:
                                        direct_tasks.append({
                                            "label": ex_p.name,
                                            "reg_path": ex_p,
                                            "is_pdf": False,
                                            "pdf_idx": 0,
                                            "page_num_hint": None,
                                        })

                        shutil.rmtree(temp_extract_dir, ignore_errors=True)
                        st.info(f"총 {len(direct_tasks)}개 지면이 준비되었습니다. AI 분석을 시작합니다.")

                        p_bar = st.progress(0.0)
                        s_text = st.empty()
                        results_table = []

                        try:
                            for idx, item in enumerate(direct_tasks):
                                lbl = item["label"]
                                reg_path: Path = item["reg_path"]
                                pdf_idx: int = item["pdf_idx"]
                                s_text.text(f"[{idx+1}/{len(direct_tasks)}] '{lbl}' 지면 분석 중...")
                                try:
                                    embedded_images = None
                                    probe = None
                                    if item["is_pdf"]:
                                        probe, raw_img = probe_pdf_page(reg_path, page_idx=pdf_idx, scale=render_scale)
                                        embedded_images = probe.embedded_images
                                    else:
                                        with Image.open(reg_path) as _raw:
                                            raw_img = _raw.convert("RGB")

                                    if use_preproc:
                                        vlm_img, archive_img, applied_angle = preprocess_for_ocr_and_archive(raw_img)
                                    else:
                                        vlm_img = archive_img = raw_img
                                        applied_angle = 0.0

                                    path_hints_obj = parse_path_hints(reg_path)
                                    page_hints = {
                                        "issue_date": path_hints_obj.issue_date,
                                        "page_num": item["page_num_hint"] or path_hints_obj.page_num,
                                        "issue_number": path_hints_obj.issue_number,
                                    }
                                    digital_hint = None
                                    if probe and probe.has_digital_text and not probe.is_scanned_page and probe.extracted_text:
                                        if is_clean_extracted_text(probe.extracted_text):
                                            digital_hint = probe.extracted_text

                                    db.register_files([reg_path], auto_dedup=True)
                                    base_tid = make_task_id(reg_path)
                                    db_tid = (
                                        f"{base_tid}_p{pdf_idx + 1:02d}"
                                        if (item["is_pdf"] and item["page_num_hint"] is not None)
                                        else base_tid
                                    )

                                    res = engine.analyze_page(
                                        vlm_img,
                                        system_instruction=curr_custom_sys_prompt,
                                        page_hints=page_hints,
                                        digital_text_hint=digital_hint,
                                    )
                                    res.applied_deskew_angle = float(applied_angle)
                                    ubm = getattr(res, "_usage_by_model", None) or {}
                                    if ubm:
                                        for m_name, mu in ubm.items():
                                            c_type = "vlm_layout" if m_name == engine.model_name else "vlm_grounding_visual"
                                            db.record_usage(
                                                task_id=db_tid,
                                                call_type=c_type,
                                                model=m_name,
                                                prompt_tokens=mu.get("prompt_tokens", 0),
                                                output_tokens=mu.get("output_tokens", 0),
                                                total_tokens=mu.get("total_tokens", 0),
                                            )
                                    else:
                                        u_vlm = getattr(res, "_usage", None) or getattr(engine, "last_usage", None)
                                        if u_vlm and u_vlm.get("total_tokens", 0) > 0:
                                            db.record_usage(
                                                task_id=db_tid,
                                                call_type="vlm_layout",
                                                model=engine.model_name,
                                                prompt_tokens=u_vlm.get("prompt_tokens", 0),
                                                output_tokens=u_vlm.get("output_tokens", 0),
                                                total_tokens=u_vlm.get("total_tokens", 0),
                                            )

                                    pdf_reference_texts: Dict[str, str] = {}
                                    if probe and probe.has_digital_text and not probe.is_scanned_page and item["is_pdf"]:
                                        try:
                                            with pdfium.PdfDocument(str(reg_path)) as doc:
                                                pdf_page = doc[pdf_idx]
                                                for art in res.articles:
                                                    if art.layout_segments:
                                                        b_texts = [
                                                            extract_pdf_box_text(pdf_page, seg.box)
                                                            for seg in art.layout_segments
                                                            if seg.box
                                                        ]
                                                        dig_full = "\n".join(t for t in b_texts if t).strip()
                                                        if dig_full and is_clean_extracted_text(dig_full):
                                                            pdf_reference_texts[art.id] = dig_full
                                                            if len(dig_full) > 40 and len((art.body_text or "").strip()) < 20:
                                                                art.body_text = dig_full
                                        except Exception:
                                            pass

                                    if not use_mock_flag and curr_reocr_mode != "off":
                                        s_text.text(f"[{idx+1}/{len(direct_tasks)}] '{lbl}' 1.5차 정밀 크롭 재독해 중...")
                                        res, reocr_stats = engine.refine_page_articles(vlm_img, res, mode=curr_reocr_mode)
                                        ru = (reocr_stats or {}).get("usage") or {}
                                        if ru.get("total_tokens", 0) > 0:
                                            db.record_usage(
                                                task_id=db_tid,
                                                call_type="vlm_precision_reocr",
                                                model=getattr(engine, "reocr_model", engine.model_name),
                                                prompt_tokens=ru.get("prompt_tokens", 0),
                                                output_tokens=ru.get("output_tokens", 0),
                                                total_tokens=ru.get("total_tokens", 0),
                                            )

                                    raw_res = res.model_copy(deep=True)
                                    v_sum = None

                                    if up_ai_verify and not verifier.mock_mode:
                                        s_text.text(f"[{idx+1}/{len(direct_tasks)}] '{lbl}' 2차 AI 교열 중 ({verifier.model_name})...")
                                        try:
                                            async def _run_direct_verify():
                                                cur_v = verifier
                                                fb_v = None
                                                try:
                                                    p_to = max(30.0, float(getattr(settings, "verifier_page_timeout_sec", 360.0)))
                                                    if is_exaone_model(cur_v.model_name):
                                                        p_to = max(p_to, 720.0)
                                                    try:
                                                        up_res, page_sum = await asyncio.wait_for(
                                                            cur_v.verify_page_articles_batch_async(
                                                                res,
                                                                reference_texts=pdf_reference_texts or None,
                                                                page_deadline_sec=max(15.0, p_to - 15.0) if is_exaone_model(cur_v.model_name) else None,
                                                            ),
                                                            timeout=p_to,
                                                        )
                                                    except Exception as loc_err:
                                                        fb_model = (getattr(settings, "verifier_fallback_model", "") or "").strip()
                                                        can_fb = (
                                                            is_local_model(cur_v.model_name)
                                                            and is_local_connection_error(loc_err)
                                                            and fb_model
                                                            and not is_local_model(fb_model)
                                                            and (not is_exaone_model(fb_model) or bool((curr_exaone_key or "").strip()))
                                                        )
                                                        if not can_fb:
                                                            raise
                                                        fb_v = AITextVerifier(
                                                            api_key=curr_gemini_key,
                                                            model_name=fb_model,
                                                            exaone_api_key=curr_exaone_key,
                                                            exaone_base_url=settings.exaone_base_url,
                                                            exaone_reasoning_effort=curr_exaone_effort,
                                                            custom_system_prompt=curr_custom_ver_prompt,
                                                        )
                                                        cur_v = fb_v
                                                        up_res, page_sum = await asyncio.wait_for(
                                                            cur_v.verify_page_articles_batch_async(
                                                                res,
                                                                reference_texts=pdf_reference_texts or None,
                                                                page_deadline_sec=max(15.0, p_to - 15.0) if is_exaone_model(cur_v.model_name) else None,
                                                            ),
                                                            timeout=p_to,
                                                        )

                                                    cap_use: Dict[str, Any] = {}
                                                    if any((va.caption or "").strip() for va in (up_res.visual_assets or [])):
                                                        try:
                                                            up_res, cap_use = await asyncio.wait_for(
                                                                cur_v.verify_page_captions_async(up_res),
                                                                timeout=min(60.0, p_to),
                                                            )
                                                        except Exception:
                                                            cap_use = {}
                                                    return up_res, page_sum, cur_v.model_name, getattr(cur_v, "last_usage", None), cap_use
                                                finally:
                                                    try:
                                                        await verifier.aclose()
                                                    except Exception:
                                                        pass
                                                    if fb_v is not None:
                                                        try:
                                                            await fb_v.aclose()
                                                        except Exception:
                                                            pass

                                            res, v_sum, used_v_model, v_last_usage, cap_usage = asyncio.run(_run_direct_verify())
                                            vu = getattr(v_sum, "total_usage", None) or v_last_usage
                                            if vu and vu.get("total_tokens", 0) > 0:
                                                db.record_usage(
                                                    task_id=db_tid,
                                                    call_type="ai_verification",
                                                    model=used_v_model,
                                                    prompt_tokens=vu.get("prompt_tokens", 0),
                                                    output_tokens=vu.get("output_tokens", 0),
                                                    total_tokens=vu.get("total_tokens", 0),
                                                )
                                            if cap_usage and int(cap_usage.get("total_tokens", 0) or 0) > 0:
                                                db.record_usage(
                                                    task_id=db_tid,
                                                    call_type="caption_verification",
                                                    model=used_v_model,
                                                    prompt_tokens=int(cap_usage.get("prompt_tokens", 0) or 0),
                                                    output_tokens=int(cap_usage.get("output_tokens", 0) or 0),
                                                    total_tokens=int(cap_usage.get("total_tokens", 0) or 0),
                                                )
                                        except Exception as v_err:
                                            st.warning(f"'{lbl}' AI 교열 경고(1차 원문 유지): {v_err}")

                                    res = annotate_page_hanja(res)
                                    if item["page_num_hint"] and not res.page_num:
                                        res.page_num = item["page_num_hint"]

                                    if res.issue_date:
                                        date_str = sanitize_filename(str(res.issue_date).replace(".", "-").replace("/", "-"), max_len=24)
                                        p_str = f"p{res.page_num:02d}" if res.page_num else f"p{pdf_idx + 1:02d}"
                                        out_folder = f"{date_str}_{p_str}"
                                    else:
                                        out_folder = sanitize_filename(db_tid, max_len=60)
                                    out_dir = settings.dataset_output_dir / out_folder
                                    existing_owner = db.find_task_by_output_dir(out_dir)
                                    if existing_owner is not None and existing_owner.task_id != db_tid:
                                        out_dir = settings.dataset_output_dir / f"{out_folder}_{sanitize_filename(db_tid, max_len=24)}"

                                    save_page_assets(
                                        image=archive_img,
                                        page_result=res,
                                        output_dir=out_dir,
                                        padding_ratio=curr_padding_ratio,
                                        raw_page_result=raw_res if up_ai_verify else None,
                                        verification_summary=v_sum,
                                        embedded_images=embedded_images,
                                    )

                                    search_engine.index_page_articles(res, out_dir)
                                    flagged_reasons = [
                                        f"[{r.article_id}] {r.reinspection_reason or '원문 훼손 의심'}"
                                        for r in (v_sum.articles_reports if v_sum is not None else [])
                                        if r.needs_reinspection
                                    ]
                                    needs_rev = bool(flagged_reasons)
                                    reinspection_reason = " | ".join(flagged_reasons)[:600] if flagged_reasons else None
                                    db.set_task_status(
                                        task_id=db_tid,
                                        status="needs_review" if needs_rev else "completed",
                                        issue_date=res.issue_date,
                                        page_num=res.page_num,
                                        output_dir=str(out_dir),
                                        error_message=reinspection_reason if needs_rev else None,
                                        review_notes=reinspection_reason if needs_rev else None,
                                        clear_error=(not needs_rev),
                                    )

                                    results_table.append({
                                        "대상": lbl,
                                        "발행일": res.issue_date or "-",
                                        "면수": f"{res.page_num}면" if res.page_num else "-",
                                        "기사 수": len(res.articles),
                                        "시각 자산 수": len(res.visual_assets),
                                        "저장 폴더": out_dir.name,
                                    })
                                except Exception as e:
                                    st.error(f"'{lbl}' 처리 실패: {e}")

                                p_bar.progress((idx + 1) / len(direct_tasks))
                        finally:
                            verifier.close()

                        auto_merged = find_and_merge_continued_articles(settings.dataset_output_dir)

                        s_text.text("모든 지면 분석 완료!")
                        get_cached_scan(settings.dataset_input_dir, force_refresh=True)
                        st.success(f"총 {len(results_table)}개 지면 처리 완료! (지면 간 연계 기사 {len(auto_merged)}건 자동 병합됨)")
                        st.dataframe(results_table, width='stretch')

            with up_btn2:
                if st.button("📥 data/input 폴더에 저장 및 배치 큐 등록", width='stretch', key="btn_queue_direct"):
                    registered_count = 0
                    for ufile in uploaded_files:
                        dest = settings.dataset_input_dir / Path(ufile.name).name
                        with open(dest, "wb") as f:
                            f.write(ufile.getbuffer())
                        if dest.suffix.lower() == ".pdf":
                            registered_count += db.register_files([dest], auto_dedup=True)
                        else:
                            imported = import_newspaper_document(dest, settings.dataset_input_dir)
                            registered_count += db.register_files(imported, auto_dedup=True)
                    get_cached_scan(settings.dataset_input_dir, force_refresh=True)
                    st.success(f"파일들이 저장되었으며, 총 {registered_count}건의 지면이 대기 큐에 등록되었습니다 (중복 자동 정리 완료).")

    # 다른 로컬 폴더 경로 서브탭
    with ingest_sub2:
        candidate_folders = []
        if Path("sample").exists():
            candidate_folders.extend([str(p) for p in Path("sample").glob("*") if p.is_dir()])
        default_folder_str = candidate_folders[0] if candidate_folders else str(settings.dataset_input_dir)

        c_f1, c_f2 = st.columns([3, 1])
        with c_f1:
            target_folder_path = st.text_input("수집 대상 로컬 폴더 경로", value=default_folder_str)
        with c_f2:
            if candidate_folders:
                sel_cand = st.selectbox("감지된 샘플 폴더", options=["(직접 입력)"] + candidate_folders)
                if sel_cand != "(직접 입력)":
                    target_folder_path = sel_cand

        scan_folder_p = Path(target_folder_path)
        valid_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".pdf"}

        if scan_folder_p.exists() and scan_folder_p.is_dir():
            folder_scan = get_cached_scan(scan_folder_p)
            st.caption(
                f"폴더 내 발견된 문서 파일: **{folder_scan.total_files_count:,}개** "
                f"(신규 {folder_scan.new_files_count:,} · 등록됨 {folder_scan.registered_files_count:,} · 중복 {folder_scan.duplicate_files_count:,})"
            )

            f_btn1, f_btn2 = st.columns(2)
            with f_btn1:
                if st.button("📥 이 폴더의 모든 지면을 배치 큐(DB)에 일괄 등록", width='stretch', key="btn_queue_folder"):
                    new_paths = [Path(item.file_path) for item in folder_scan.new_files]
                    cnt = db.register_files(new_paths, auto_dedup=True) if new_paths else 0
                    get_cached_scan(scan_folder_p, force_refresh=True)
                    get_cached_scan(settings.dataset_input_dir, force_refresh=True)
                    st.success(f"성공! 총 {cnt}건의 파일이 배치 대기 큐에 등록되었습니다 (중복 자동 정리 완료).")
            with f_btn2:
                if st.button("🧹 중복 대기 작업 정리 (Deduplicate)", width='stretch', key="btn_dedup_folder"):
                    dedup_res = db.deduplicate_tasks()
                    get_cached_scan(scan_folder_p, force_refresh=True)
                    st.success(f"정리 완료: {dedup_res.get('deleted_count', 0)}건의 중복 제거됨.")
        else:
            st.warning(f"폴더를 찾을 수 없습니다: `{target_folder_path}`")


# =============================================================================
# TAB 2: AI 분석 & 배치 모니터 (Batch & AI Monitor)
# =============================================================================
with tab_batch:
    st.markdown("#### ⚡ AI 비전 지면 구조화 & 대량 배치 모니터링")
    st.markdown(
        '<div class="workflow-nav-desc">'
        '등록된 대기 지면들을 비동기 병렬 워커로 일괄 분석하고 실시간 작업 큐와 토큰 소비량을 모니터링합니다. '
        '배치 실행 전 <b>중복 대기 작업이 자동 정리</b>되고, 완료 즉시 <b>지면 간 연계 기사가 자동 통합</b>됩니다.'
        '</div>',
        unsafe_allow_html=True,
    )

    if "batch_toast" in st.session_state:
        st.success(st.session_state.pop("batch_toast"))

    tot = stats["total"]
    comp = stats["completed"]
    pend = stats["pending"]
    proc = stats["processing"]
    fail = stats["failed"]
    needs_rev = stats.get("needs_review", 0)
    prog_pct = (comp / tot) if tot > 0 else 0.0

    # 4단 메트릭 카드
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            f'<div class="shadcn-card"><div class="shadcn-card-title">전체 등록 지면</div>'
            f'<div class="shadcn-card-value">{tot:,}</div>'
            f'<div class="shadcn-card-sub">큐에 등록된 총 지면</div></div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f'<div class="shadcn-card"><div class="shadcn-card-title">처리 완료 (Completed)</div>'
            f'<div class="shadcn-card-value" style="color:#047857;">{comp:,}</div>'
            f'<div class="shadcn-card-sub">구조화·교열 저장 완료</div></div>',
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f'<div class="shadcn-card"><div class="shadcn-card-title">처리 대기 (Pending)</div>'
            f'<div class="shadcn-card-value" style="color:#b45309;">{pend:,}</div>'
            f'<div class="shadcn-card-sub">실행 중 {proc:,}건</div></div>',
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            f'<div class="shadcn-card"><div class="shadcn-card-title">실패 / 재검수</div>'
            f'<div class="shadcn-card-value" style="color:#b91c1c;">{fail + needs_rev:,}</div>'
            f'<div class="shadcn-card-sub">실패 {fail:,} · 검수대기 {needs_rev:,}</div></div>',
            unsafe_allow_html=True,
        )

    st.progress(prog_pct, text=f"전체 아카이빙 완료 진행률: {prog_pct * 100:.1f}% ({comp}/{tot} 지면)")

    st.markdown("---")
    st.markdown("##### 🚀 배치 작업 실행 및 제어")

    b_act1, b_act_w, b_act2, b_act_stop, b_act3, b_act4 = st.columns([0.9, 1.1, 1.5, 0.9, 0.9, 0.9])

    with b_act1:
        batch_n = st.selectbox("배치 처리 수량", options=[5, 10, 25, 50, 100, 200], index=0)

    with b_act_w:
        active_workers = st.slider(
            "⚡ 동시 워커 수",
            min_value=1,
            max_value=10,
            value=curr_workers,
            key="tab2_workers_slider",
            help="비동기로 병렬 처리할 작업자(스레드) 수입니다. API 동시 호출 및 이미지 크롭/OCR 속도를 제어합니다.",
        )
        if active_workers != st.session_state.get("custom_workers"):
            st.session_state["custom_workers"] = active_workers

    batch_snap = batch_mgr.snapshot()
    is_batch_active = bool(batch_snap["is_running"])

    with b_act2:
        btn_label = f"▶️ AI 배치 시작하기 ({batch_n}건 / 워커 {active_workers}개)"
        if st.button(btn_label, type="primary", width='stretch', key="btn_run_batch_main", disabled=is_batch_active):
            is_mock = curr_model.startswith("mock") or (not bool(curr_gemini_key))
            engine = GeminiVisionEngine(
                api_key="MOCK" if is_mock else curr_gemini_key,
                model_name="mock" if is_mock else curr_model,
                mock_mode=is_mock,
                thinking_level=curr_thinking_level,
                media_resolution=curr_media_resolution,
                service_tier=curr_service_tier,
                reocr_model=curr_reocr_model,
                enable_local_layout_hint=curr_local_layout_hint,
            )

            orchestrator = BatchOrchestrator(
                db=db,
                engine=engine,
                max_workers=active_workers,
                padding_ratio=curr_padding_ratio,
                max_retries=curr_max_retries,
                enable_ai_verification=settings.enable_ai_verification,
                verifier_model=curr_verifier_model,
                reocr_mode=curr_reocr_mode,
                exaone_api_key=curr_exaone_key,
                exaone_reasoning_effort=curr_exaone_effort,
                custom_system_instruction=curr_custom_sys_prompt,
                custom_verifier_prompt=curr_custom_ver_prompt,
                output_dir=settings.dataset_output_dir,
                log_callback=batch_mgr.append_log,
                progress_callback=batch_mgr.update_progress,
            )

            batch_mgr.start(
                orchestrator=orchestrator,
                limit=batch_n,
                auto_dedup=True,
                auto_merge_continuity=True,
            )
            batch_mgr.append_log(f"⚡ 백그라운드 병렬 워커 {active_workers}개로 {batch_n}개 지면 배치를 시작합니다.")
            st.rerun()

    with b_act_stop:
        if st.button("⏹️ 배치 중지", width='stretch', key="btn_stop_batch_main", disabled=not is_batch_active):
            if batch_mgr.request_stop():
                st.toast("안전 중지 요청을 전송했습니다. 진행 중인 지면 저장 후 중단됩니다.", icon="⏹️")
            st.rerun()

    @st.fragment(run_every=1.5 if is_batch_active else None)
    def render_live_batch_monitor():
        snap = batch_mgr.snapshot()
        was_running = bool(st.session_state.get("_batch_was_running", False))
        is_now_running = bool(snap["is_running"])
        st.session_state["_batch_was_running"] = is_now_running
        if was_running and not is_now_running:
            st.rerun(scope="app")

        done_c, total_c, desc_s = snap["progress"]
        if snap["is_running"]:
            pct = (done_c / total_c) if total_c > 0 else 0.0
            st.progress(pct, text=f"⚡ 백그라운드 배치 진행 중: {done_c}/{total_c} 지면 ({pct*100:.1f}%)")
            if desc_s:
                st.info(f"🔄 **실시간 진행 상태:** {desc_s}")
        elif snap["last_error"]:
            st.error(f"❌ 배치 실행 중 오류 발생: {snap['last_error']}")
        elif snap["last_result"]:
            br = snap["last_result"]
            st.success(
                f"✅ 최근 배치 완료: 성공 {br.get('success', 0)}/{br.get('total', 0)}건 "
                f"(연계 기사 {br.get('merged_stories', 0)}건 자동 병합됨)"
            )

        if snap["logs"]:
            lines_html = "".join(
                f'<div class="live-console-line"><span class="live-console-ts">{html.escape(l[:10])}</span>'
                f'<span class="live-console-msg">{html.escape(l[10:])}</span></div>'
                for l in snap["logs"][-14:]
            )
            st.markdown(f'<div class="live-console-box">{lines_html}</div>', unsafe_allow_html=True)

    render_live_batch_monitor()

    with b_act3:
        if st.button("🔄 실패 건 재시도하기", width='stretch', key="btn_reset_failed"):
            reset_c = db.reset_failed_tasks()
            st.toast(f"실패했던 작업 {reset_c}건이 대기 상태로 다시 등록되었습니다.", icon="🔄")
            st.rerun()

    with b_act4:
        if st.button("🧹 중복 큐 정리하기", width='stretch', key="btn_dedup_batch_tab"):
            res = db.deduplicate_tasks()
            st.toast(f"중복 작업 {res.get('deleted_count', 0)}건이 안전하게 정리되었습니다.", icon="🧹")
            st.rerun()

    st.markdown("---")
    queue_hdr_col1, queue_hdr_col2 = st.columns([3, 1])
    with queue_hdr_col1:
        st.markdown("##### 📋 실시간 작업 큐 상태 (Live Task Queue - KST 기준)")
    with queue_hdr_col2:
        auto_refresh_queue = st.checkbox("⏱️ 3초 주기 자동 새로고침", value=False, help="체크 시 작업 큐 테이블을 3초마다 자동으로 갱신하여 백그라운드 진행 상태를 모니터링합니다.")

    # 실시간 작업 큐 뷰어 (자동 리프레시 지원)
    @st.fragment(run_every=3 if auto_refresh_queue else None)
    def render_live_task_queue():
        q_filter = st.radio(
            "상태 필터링:",
            ["전체", "⏳ 대기 (pending)", "🟢 완료 (completed)", "⚠️ 검수 대기 (needs_review)", "❌ 실패 (failed)"],
            horizontal=True,
            key="queue_status_filter_radio",
        )

        if q_filter.startswith("⏳"):
            tasks = db.get_tasks_by_status(["pending"], limit=50)
        elif q_filter.startswith("🟢"):
            tasks = db.get_tasks_by_status(["completed"], limit=50)
        elif q_filter.startswith("⚠️"):
            tasks = db.get_tasks_by_status(["needs_review"], limit=50)
        elif q_filter.startswith("❌"):
            tasks = db.get_tasks_by_status(["failed"], limit=50)
        else:
            tasks = db.get_all_tasks(limit=50)

        # 현재 큐 현황 요약 배너
        stats_now = db.get_stats()
        st.caption(
            f"⚡ 실시간 DB 상태: 전체 {stats_now['total']:,}건 | "
            f"대기(pending) {stats_now['pending']:,}건 | "
            f"완료 {stats_now['completed']:,}건 | "
            f"검수대기 {stats_now.get('needs_review', 0):,}건 | "
            f"실패 {stats_now['failed']:,}건 "
            f"(한국 시간: {datetime.datetime.now(KST).strftime('%H:%M:%S')})"
        )

        if tasks:
            rows = []
            for t in tasks:
                st_text = t.status
                if t.status == "completed": st_text = "🟢 완료"
                elif t.status == "pending": st_text = "⏳ 대기"
                elif t.status == "processing": st_text = "⚡ 처리 중"
                elif t.status == "needs_review": st_text = "⚠️ 재검수 필요"
                elif t.status == "failed": st_text = "❌ 실패"

                rows.append({
                    "작업 ID": t.task_id,
                    "상태": st_text,
                    "발행일": t.issue_date or "-",
                    "면수": f"{t.page_num}면" if t.page_num else "-",
                    "재시도": t.retry_count,
                    "비고 / 오류": t.error_message or t.review_notes or "-",
                    "최종 갱신 (KST)": format_to_kst(t.updated_at),
                })
            st.dataframe(rows, width='stretch')
        else:
            st.info("해당 상태의 작업이 없습니다.")

    render_live_task_queue()


# =============================================================================
# TAB 3: 지면 인스펙터 & QA 검수 (Inspector & QA)
# =============================================================================
with tab_qa:
    st.markdown("#### 🔍 시각적 레이아웃 인스펙터 & AI 교열 데이터 검수 (QA)")
    st.markdown(
        '<div class="workflow-nav-desc">'
        'AI가 감지한 바운딩 박스를 원본 지면과 대조 검수하고, '
        'AI가 수행한 오탈자·오독 교정 내역을 확인하여 최종 승인합니다.'
        '</div>',
        unsafe_allow_html=True,
    )

    pending_jump = st.session_state.pop("_pending_qa_jump", None)
    if isinstance(pending_jump, dict):
        if pending_jump.get("status") != "needs_review":
            st.session_state["qa_filter_radio"] = "전체 완료 지면"
        if pending_jump.get("task_id"):
            st.session_state["qa_search_input"] = pending_jump["task_id"]
            st.session_state["qa_page_num"] = 1
            st.session_state["qa_chosen_page_select"] = pending_jump["task_id"]

    f_c1, f_c2, f_c3 = st.columns([2, 1.5, 0.8])
    with f_c1:
        qa_filter = st.radio(
            "검수 대상 필터:",
            ["⚠️ AI 교열 재검수 필요 (needs_review)만", "전체 완료 지면"],
            horizontal=True,
            key="qa_filter_radio",
        )
    with f_c2:
        qa_search = st.text_input(
            "지면 검색 (ID·날짜·경로)",
            value="",
            placeholder="예: 1988-05-15, p01...",
            key="qa_search_input",
        )
    with f_c3:
        needs_cnt = stats.get("needs_review", 0)
        st.markdown(f'<div style="padding-top:24px;"><span class="shadcn-badge badge-warning">검수 대기: {needs_cnt:,}장</span></div>', unsafe_allow_html=True)

    qa_statuses = ["needs_review"] if qa_filter.startswith("⚠️") else ["completed", "needs_review"]
    qa_page_size = 50
    _, total_matching_qa = db.query_tasks(statuses=qa_statuses, search=qa_search, require_output_dir=True, limit=1, offset=0)
    total_qa_pages = max(1, (total_matching_qa + qa_page_size - 1) // qa_page_size)
    if "qa_page_num" in st.session_state:
        st.session_state["qa_page_num"] = max(1, min(int(st.session_state["qa_page_num"]), total_qa_pages))
    cur_qa_page = max(1, min(int(st.session_state.get("qa_page_num", 1)), total_qa_pages))

    if total_matching_qa > qa_page_size:
        pg_c1, pg_c2 = st.columns([1, 3])
        with pg_c1:
            cur_qa_page = int(
                st.number_input(
                    f"페이지 (총 {total_qa_pages}페이지 / {total_matching_qa:,}건)",
                    min_value=1,
                    max_value=total_qa_pages,
                    value=cur_qa_page,
                    key="qa_page_num",
                )
            )
        with pg_c2:
            st.caption(f"현재 표시 구간: {(cur_qa_page - 1) * qa_page_size + 1}~{min(cur_qa_page * qa_page_size, total_matching_qa)} / 전체 {total_matching_qa:,}건")

    done_t, _ = db.query_tasks(
        statuses=qa_statuses,
        search=qa_search,
        require_output_dir=True,
        limit=qa_page_size,
        offset=(cur_qa_page - 1) * qa_page_size,
    )

    if not done_t:
        st.info("선택한 필터 조건에 해당하는 지면이 없습니다.")
    else:
        select_map = {}
        for t in done_t:
            prefix = "⚠️ [재점검] " if t.status == "needs_review" else "🟢 "
            date_p = t.issue_date or "날짜 미상"
            page_p = f"{t.page_num}면" if t.page_num else "지면"
            select_map[t.task_id] = f"{prefix} {date_p} ({page_p}) · {t.task_id}"

        if st.session_state.get("qa_chosen_page_select") not in select_map:
            st.session_state["qa_chosen_page_select"] = next(iter(select_map.keys()))

        chosen_id = st.selectbox(
            "검수 대상 지면 선택:",
            options=list(select_map.keys()),
            format_func=lambda k: select_map.get(k, k),
            key="qa_chosen_page_select",
        )

        curr_t = next(t for t in done_t if t.task_id == chosen_id)
        out_dir = Path(curr_t.output_dir)

        if curr_t.status == "needs_review":
            app_c1, app_c2 = st.columns([3, 1])
            with app_c1:
                st.warning(f"⚠️ **[검수 필요 지면]** 사유: {curr_t.error_message or curr_t.review_notes or 'AI 안전 가드레일 감지 (숫자 또는 원문 손상 의심)'}")
            with app_c2:
                if st.button("✅ 검수 승인하기 (Approve)", type="primary", width='stretch', key=f"btn_approve_{curr_t.task_id}"):
                    db.set_task_status(curr_t.task_id, status="completed", clear_error=True)
                    st.success("지면 상태가 정상(completed)으로 승인되었어요!")
                    st.rerun()

        meta_p = out_dir / "page_meta.json"
        raw_meta_p = out_dir / "page_meta_raw.json"
        overlay_p = out_dir / "debug_overlay.jpg"

        top_l, top_r = st.columns([3, 1])
        with top_l:
            st.markdown(f"**산출물 경로:** `{out_dir}`")
        with top_r:
            qa_zip_key = f"qa_ready_zip_{curr_t.task_id}"
            if st.session_state.get(qa_zip_key) and Path(st.session_state[qa_zip_key]).exists():
                with open(st.session_state[qa_zip_key], "rb") as zf:
                    st.download_button(
                        label="⬇️ ZIP 다운로드",
                        data=zf.read(),
                        file_name=f"{out_dir.name}_archive.zip",
                        mime="application/zip",
                        width='stretch',
                        key=f"dl_qa_zip_{curr_t.task_id}",
                    )
            else:
                if st.button("📦 전체 산출물 ZIP 생성", width='stretch', key=f"mk_qa_zip_{curr_t.task_id}"):
                    zip_p = create_page_zip(out_dir)
                    st.session_state[qa_zip_key] = str(zip_p)
                    st.rerun()

        st.markdown("---")
        q_l, q_r = st.columns([1, 1])

        meta_d = {}
        if meta_p.exists():
            with open(meta_p, "r", encoding="utf-8") as f:
                meta_d = json.load(f)

        raw_meta_d = {}
        if raw_meta_p.exists():
            try:
                with open(raw_meta_p, "r", encoding="utf-8") as rf:
                    raw_meta_d = json.load(rf)
            except Exception:
                raw_meta_d = {}

        arts = meta_d.get("articles", [])
        v_assets = meta_d.get("visual_assets", [])

        # 선택된 기사 인덱스 추적 및 포커스 영역(focus_box) 계산 (텍스트-이미지 양방향 하이라이트)
        sel_art_key = f"qa_sel_art_{chosen_id}"
        cur_sel_idx = st.session_state.get(sel_art_key, 0)
        if cur_sel_idx >= len(arts):
            cur_sel_idx = 0

        target_focus_box = None
        if arts and cur_sel_idx < len(arts):
            cur_art = arts[cur_sel_idx]
            segs = cur_art.get("layout_segments", [])
            if segs and "box" in segs[0]:
                target_focus_box = segs[0]["box"]

        # 좌측: 10배 인터랙티브 딥 줌 (Deep Zoom / Pan & Zoom) 뷰어
        saved_deskew_angle = float(meta_d.get("applied_deskew_angle") or 0.0)
        with q_l:
            st.markdown("##### 🔬 10배 인터랙티브 딥 줌 (Deep Zoom) 원본·오버레이 검수")
            v_tab1, v_tab2 = st.tabs(["🔍 인터랙티브 딥 줌 (10x Pan & Zoom)", "🖼️ 표준 정적 뷰어"])
            with v_tab1:
                orig_viewer_input = (
                    load_page_image_safe(curr_t.file_path, curr_t.page_num, deskew_angle=saved_deskew_angle)
                    if (Path(curr_t.file_path).suffix.lower() == ".pdf" or abs(saved_deskew_angle) >= 0.1)
                    else curr_t.file_path
                )
                render_deep_zoom_viewer(
                    original_image=orig_viewer_input,
                    overlay_image=overlay_p if overlay_p.exists() else None,
                    height=630,
                    focus_box=target_focus_box,
                )
            with v_tab2:
                mode = st.radio("표시 모드:", ["레이아웃 오버레이 (Overlay)", "스캔 원본 (Original)"], horizontal=True, key=f"std_mode_{chosen_id}")
                if mode.startswith("레이아웃") and overlay_p.exists():
                    show_image(str(overlay_p), caption="AI 레이아웃 검출 (파랑:기사, 초록:사진, 보라:누끼, 주황:광고)")
                elif Path(curr_t.file_path).exists():
                    show_image(load_page_image_safe(curr_t.file_path, curr_t.page_num, deskew_angle=saved_deskew_angle), caption="스캔 원본 지면")

        # 우측: 기사 메타데이터 에디터 & AI 교열
        with q_r:
            st.markdown("##### 📝 기사 메타데이터 검수 및 AI 교열 에디터")
            if arts:
                art_opts = [f"[{a.get('id')}] {a.get('headline', '')[:25]}" for a in arts]
                sel_art_idx = st.selectbox(
                    "기사 선택 (선택 시 좌측 지면 자동 줌인 포커스)",
                    range(len(arts)),
                    index=cur_sel_idx,
                    format_func=lambda i: art_opts[i],
                    key=f"sb_art_sel_{chosen_id}",
                )
                if sel_art_idx != cur_sel_idx:
                    st.session_state[sel_art_key] = sel_art_idx
                    st.rerun()

                target_art_d = arts[sel_art_idx]
                art_id_str = str(target_art_d.get("id") or f"idx_{sel_art_idx}")

                st.markdown(
                    f"""
                    <div style="margin-bottom:12px;">
                        <span class="article-meta-chip">🏷️ 제호: {html.escape(str(meta_d.get('masthead') or '국립경국대신문'))}</span>
                        <span class="article-meta-chip">📅 발행일: {html.escape(str(meta_d.get('issue_date') or '미상'))}</span>
                        <span class="article-meta-chip">📰 호수: {html.escape(str(meta_d.get('issue_number') or '미상'))}</span>
                        <span class="article-meta-chip">📄 면수: {html.escape(str(meta_d.get('page_num') or '1'))}면</span>
                        <span class="article-meta-chip">📂 분류: {html.escape(str(target_art_d.get('category') or '일반'))}</span>
                        <span class="article-meta-chip">✍️ 기자: {html.escape(str(target_art_d.get('byline') or '미상'))}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                new_hl = st.text_input("기사 표제(Headline)", value=target_art_d.get("headline", ""), key=f"qa_hl_{chosen_id}_{art_id_str}")
                new_sub = st.text_input("기사 부제(Subtitle)", value=target_art_d.get("subtitle", "") or "", key=f"qa_sub_{chosen_id}_{art_id_str}")
                meta_e1, meta_e2, meta_e3 = st.columns(3)
                with meta_e1:
                    new_byl = st.text_input("담당 기자(Byline)", value=target_art_d.get("byline", "") or "", key=f"qa_byl_{chosen_id}_{art_id_str}")
                with meta_e2:
                    new_cat = st.text_input("기사 분류(Category)", value=target_art_d.get("category", "") or "일반", key=f"qa_cat_{chosen_id}_{art_id_str}")
                with meta_e3:
                    cur_dir = target_art_d.get("text_direction", "horizontal")
                    dir_opts = ["horizontal", "vertical"]
                    new_dir = st.selectbox(
                        "조판 방향",
                        options=dir_opts,
                        index=dir_opts.index(cur_dir) if cur_dir in dir_opts else 0,
                        key=f"qa_dir_{chosen_id}_{art_id_str}",
                    )

                new_body = st.text_area("기사 본문 텍스트", value=target_art_d.get("body_text", ""), height=220, key=f"qa_body_{chosen_id}_{art_id_str}")

                # 연계 기사(continuation) 및 연결 시각 자산 편집
                with st.expander("🔗 연계 기사(Continuation) · 첨부 사진 연결 편집"):
                    cur_cont = target_art_d.get("continuation") or {}
                    cont_c1, cont_c2, cont_c3 = st.columns(3)
                    cont_dirs = ["none", "to_page", "from_page"]
                    cur_cdir = cur_cont.get("direction") or "none"
                    with cont_c1:
                        new_cont_dir = st.selectbox(
                            "연계 방향",
                            options=cont_dirs,
                            index=cont_dirs.index(cur_cdir) if cur_cdir in cont_dirs else 0,
                            key=f"qa_cdir_{chosen_id}_{art_id_str}",
                        )
                    with cont_c2:
                        new_cont_page = st.number_input(
                            "대상 면 번호",
                            min_value=0,
                            max_value=64,
                            value=int(cur_cont.get("target_page") or 0),
                            key=f"qa_cp_{chosen_id}_{art_id_str}",
                        )
                    with cont_c3:
                        new_cont_note = st.text_input(
                            "연계 문구(Note)",
                            value=cur_cont.get("note") or "",
                            key=f"qa_cnote_{chosen_id}_{art_id_str}",
                        )
                    avail_va_ids = [str(v.get("id")) for v in v_assets if v.get("id")]
                    cur_attached = [str(x) for x in (target_art_d.get("attached_image_ids") or []) if str(x) in avail_va_ids]
                    new_attached_ids = st.multiselect(
                        "연결된 시각 자산 ID (attached_image_ids)",
                        options=avail_va_ids,
                        default=cur_attached,
                        key=f"qa_att_{chosen_id}_{art_id_str}",
                    )

                inline_caption_edits: Dict[str, str] = {}
                if new_attached_ids:
                    with st.expander(f"📷 연결된 사진 캡션 바로 확인 및 수정 ({len(new_attached_ids)}건)", expanded=True):
                        _c_date = str(meta_d.get("issue_date") or "unknown_date").replace(".", "-").replace("/", "-")
                        _p_num = int(meta_d.get("page_num") or 1)
                        for att_id in new_attached_ids:
                            v_match = next((v for v in v_assets if str(v.get("id")) == att_id), None)
                            if v_match is None:
                                continue
                            ic1, ic2 = st.columns([1, 2.4])
                            with ic1:
                                prev_file = _find_visual_asset_preview_file(
                                    out_dir, att_id, str(v_match.get("asset_type") or "photo"), _c_date, _p_num
                                )
                                if prev_file and prev_file.exists():
                                    show_image(str(prev_file), caption=f"{att_id} ({v_match.get('asset_type') or 'photo'})")
                                else:
                                    st.caption(f"📷 {att_id} (미리보기 없음)")
                            with ic2:
                                inline_caption_edits[att_id] = st.text_area(
                                    f"사진 캡션 [{att_id}]",
                                    value=str(v_match.get("caption") or ""),
                                    height=90,
                                    key=f"qa_inline_cap_{chosen_id}_{art_id_str}_{att_id}",
                                    help="기사 본문과 분리 저장되어 TXT/MD/CMS/ND소프트 업로드에 자동 반영됩니다.",
                                )
                        if st.button(
                            "📷 연결 사진 캡션만 바로 저장하기",
                            width="stretch",
                            key=f"btn_save_inline_caps_{chosen_id}_{art_id_str}",
                        ):
                            for v_item in meta_d.get("visual_assets", []):
                                vid = str(v_item.get("id") or "")
                                if vid in inline_caption_edits:
                                    v_item["caption"] = inline_caption_edits[vid].strip() or None
                            target_art_d["attached_image_ids"] = new_attached_ids
                            meta_d["articles"][sel_art_idx] = target_art_d
                            up_page = PageLayoutResult.model_validate(meta_d)
                            save_page_text_assets(up_page, out_dir)
                            search_engine.index_page_articles(up_page, out_dir)
                            st.session_state.pop(f"qa_ready_zip_{curr_t.task_id}", None)
                            st.success("연결된 사진 캡션이 안전하게 저장·반영되었습니다!")
                            st.rerun()

                # 1차 원본(page_meta_raw.json) vs 2차 교열본 Diff 비교 뷰
                if raw_meta_d:
                    raw_arts = raw_meta_d.get("articles", [])
                    raw_match = next((ra for ra in raw_arts if ra.get("id") == art_id_str), None)
                    if raw_match is None and sel_art_idx < len(raw_arts):
                        raw_match = raw_arts[sel_art_idx]
                    if raw_match is not None:
                        with st.expander("🔀 1차 VLM 원본 vs 현재 교열본 Diff 비교"):
                            raw_hl_s = str(raw_match.get("headline") or "")
                            if raw_hl_s != str(target_art_d.get("headline") or ""):
                                st.markdown(f"**표제 변경:** `{raw_hl_s}` → `{target_art_d.get('headline')}`")
                            raw_body_s = str(raw_match.get("body_text") or "")
                            cur_body_s = str(target_art_d.get("body_text") or "")
                            if raw_body_s == cur_body_s:
                                st.info("1차 VLM 원문 본문과 현재 본문이 동일합니다.")
                            else:
                                st.markdown(_render_text_diff_html(raw_body_s, cur_body_s), unsafe_allow_html=True)

                c_sv, c_tx, c_md = st.columns(3)
                with c_sv:
                    if st.button("💾 수정사항 저장하기", type="primary", width='stretch'):
                        target_art_d["headline"] = annotate_hanja_with_hangul(new_hl)
                        target_art_d["subtitle"] = annotate_hanja_with_hangul(new_sub) if new_sub.strip() else None
                        target_art_d["byline"] = new_byl
                        target_art_d["category"] = new_cat.strip() or "일반"
                        target_art_d["text_direction"] = new_dir
                        target_art_d["body_text"] = annotate_hanja_with_hangul(new_body)
                        target_art_d["attached_image_ids"] = new_attached_ids
                        for v_item in meta_d.get("visual_assets", []):
                            vid = str(v_item.get("id") or "")
                            if vid in inline_caption_edits:
                                v_item["caption"] = inline_caption_edits[vid].strip() or None
                        if new_cont_dir == "none":
                            target_art_d["continuation"] = None
                        else:
                            target_art_d["continuation"] = {
                                "direction": new_cont_dir,
                                "target_page": int(new_cont_page) if new_cont_page > 0 else None,
                                "note": new_cont_note.strip() or None,
                            }
                        meta_d["articles"][sel_art_idx] = target_art_d

                        with open(meta_p, "w", encoding="utf-8") as f:
                            json.dump(meta_d, f, ensure_ascii=False, indent=2)

                        up_page = PageLayoutResult.model_validate(meta_d)
                        save_page_text_assets(up_page, out_dir)
                        search_engine.index_page_articles(up_page, out_dir)
                        st.session_state.pop(f"qa_ready_zip_{curr_t.task_id}", None)
                        st.success("수정 사항(한자 독음·연계·속성·캡션 포함)이 검색 색인에 안전하게 저장되었어요!")
                        st.rerun()

                with c_tx:
                    up_page = PageLayoutResult.model_validate(meta_d)
                    up_art = Article.model_validate(target_art_d)
                    safe_dl_hl = sanitize_filename(new_hl, max_len=20)
                    st.download_button(
                        label="📄 TXT 받기",
                        data=format_article_txt(up_art, up_page),
                        file_name=f"{target_art_d.get('id')}_{safe_dl_hl}.txt",
                        width='stretch',
                    )

                with c_md:
                    st.download_button(
                        label="📑 MD 받기",
                        data=format_article_md(up_art, up_page),
                        file_name=f"{target_art_d.get('id')}_{safe_dl_hl}.md",
                        width='stretch',
                    )

                # AI 오탈자/오독 자동 교열 및 한자 독음 병기
                st.markdown("---")
                st.markdown(f"##### 🤖 AI 텍스트 검증 및 오독 교열 (경량 고속 엔진: `{curr_verifier_model}`) & 🈳 한자 독음 병기")

                v_col1, v_col2, v_col3 = st.columns(3)
                with v_col1:
                    if st.button("🔍 현재 기사 AI 오독 검증하기", width='stretch', key=f"btn_qa_verify_{sel_art_idx}"):
                        with st.spinner(f"{curr_verifier_model}로 문맥과 역사적 고유명사, 활자 오독을 정밀 검증 중이에요..."):
                            try:
                                v_engine = AITextVerifier(
                                    api_key=curr_gemini_key,
                                    model_name=curr_verifier_model,
                                    exaone_api_key=curr_exaone_key,
                                    exaone_base_url=settings.exaone_base_url,
                                    exaone_reasoning_effort=curr_exaone_effort,
                                    custom_system_prompt=curr_custom_ver_prompt,
                                )
                                try:
                                    target_art_obj = Article.model_validate(target_art_d)
                                    ctx = f"{meta_d.get('masthead', '')} {meta_d.get('issue_date', '')} {meta_d.get('page_num', '')}면"
                                    v_rep = v_engine.verify_article(target_art_obj, page_context=ctx)
                                finally:
                                    v_engine.close()
                                st.session_state[f"qa_verify_rep_{chosen_id}_{target_art_d.get('id')}"] = v_rep
                                st.rerun()
                            except Exception as ve:
                                st.error(f"검증에 실패했어요: {ve}")

                with v_col2:
                    if st.button("⚡ 지면 전체 AI 교열 & 저장하기", width='stretch', key="btn_qa_verify_all"):
                        with st.spinner(f"{curr_verifier_model}로 지면의 기사·캡션 전체에 대해 AI 교열을 수행 중이에요..."):
                            try:
                                v_engine = AITextVerifier(
                                    api_key=curr_gemini_key,
                                    model_name=curr_verifier_model,
                                    exaone_api_key=curr_exaone_key,
                                    exaone_base_url=settings.exaone_base_url,
                                    exaone_reasoning_effort=curr_exaone_effort,
                                    custom_system_prompt=curr_custom_ver_prompt,
                                )

                                async def _run_qa_page_verify(p_obj: PageLayoutResult):
                                    try:
                                        p_out, a_sum = await v_engine.verify_page_articles_batch_async(p_obj)
                                        c_stats: Dict[str, Any] = {"corrected": 0}
                                        if any((va.caption or "").strip() for va in (p_out.visual_assets or [])):
                                            try:
                                                p_out, c_stats = await v_engine.verify_page_captions_async(p_out)
                                            except Exception:
                                                pass
                                        return p_out, a_sum, c_stats
                                    finally:
                                        await v_engine.aclose()

                                try:
                                    page_obj = PageLayoutResult.model_validate(meta_d)
                                    up_page_obj, v_summary, cap_v_stats = asyncio.run(_run_qa_page_verify(page_obj))
                                finally:
                                    v_engine.close()
                                up_page_obj = annotate_page_hanja(up_page_obj)

                                save_page_text_assets(up_page_obj, out_dir)
                                search_engine.index_page_articles(up_page_obj, out_dir)
                                st.session_state.pop(f"qa_ready_zip_{curr_t.task_id}", None)
                                st.success(
                                    f"일괄 교열 완료! 기사 {v_summary.corrected_articles_count}/{v_summary.total_articles}건"
                                    f"({v_summary.total_corrections}곳), 사진 캡션 {int(cap_v_stats.get('corrected', 0) or 0)}건 보정됨."
                                )
                                st.rerun()
                            except Exception as ve:
                                st.error(f"일괄 검증에 실패했어요: {ve}")

                with v_col3:
                    if st.button("🈳 지면 한자 독음 일괄 병기하기", width='stretch', key=f"btn_qa_hanja_{chosen_id}"):
                        try:
                            page_obj = PageLayoutResult.model_validate(meta_d)
                            annotated_page = annotate_page_hanja(page_obj)
                            save_page_text_assets(annotated_page, out_dir)
                            search_engine.index_page_articles(annotated_page, out_dir)
                            st.session_state.pop(f"qa_ready_zip_{curr_t.task_id}", None)
                            st.success("지면 내 모든 기사의 한자에 한글 독음이 텍스트 자체에 안전하게 병기되었어요!")
                            st.rerun()
                        except Exception as he:
                            st.error(f"한자 병기 처리에 실패했어요: {he}")

                rep_key = f"qa_verify_rep_{chosen_id}_{target_art_d.get('id')}"
                if rep_key in st.session_state:
                    report: ArticleVerificationReport = st.session_state[rep_key]
                    if report.has_corrections:
                        diff_rows_html = "".join([
                            f'<div class="verification-diff-row">'
                            f'<span class="diff-orig">{html.escape(c.original_snippet)}</span> '
                            f'<span class="diff-arrow">➔</span> '
                            f'<span class="diff-corr">{html.escape(c.corrected_snippet)}</span> '
                            f'<span class="diff-reason">({html.escape(c.reason)})</span>'
                            f'</div>'
                            for c in report.corrections
                        ])
                        st.markdown(
                            f"""
                            <div class="verification-card has-error">
                                <div style="font-weight:700; color:#b45309; margin-bottom:8px;">
                                    ⚠️ AI가 {report.corrections_count}건의 OCR 활자 오독 및 오탈자를 감지했어요 (신뢰도: {report.confidence_score*100:.0f}%)
                                </div>
                                {diff_rows_html}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        if report.needs_reinspection:
                            st.warning(f"⚠️ 원문 텍스트 심각한 훼손 의심: {report.reinspection_reason or '재점검 권장'}")

                        if st.button("✨ 위 AI 교정본을 본문에 바로 적용하기", type="primary", width='stretch', key=f"btn_apply_v_{target_art_d.get('id')}"):
                            target_art_d["headline"] = report.verified_headline
                            if report.verified_subtitle:
                                target_art_d["subtitle"] = report.verified_subtitle
                            target_art_d["body_text"] = report.verified_body_text
                            meta_d["articles"][sel_art_idx] = target_art_d

                            with open(meta_p, "w", encoding="utf-8") as f:
                                json.dump(meta_d, f, ensure_ascii=False, indent=2)

                            up_page = PageLayoutResult.model_validate(meta_d)
                            save_page_text_assets(up_page, out_dir)
                            search_engine.index_page_articles(up_page, out_dir)
                            st.session_state.pop(f"qa_ready_zip_{curr_t.task_id}", None)
                            del st.session_state[rep_key]
                            st.success("교정본이 본문에 안전하게 적용되어 저장 및 검색 색인에 반영되었어요!")
                            st.rerun()
                    else:
                        st.markdown(
                            f"""
                            <div class="verification-card">
                                <span class="shadcn-badge badge-success">✓ 오독/오탈자 없음</span>
                                <span style="font-size:0.88rem; color:#18181b;">해당 기사의 본문 및 제목이 문맥상 자연스럽고 결함이 없어요. (신뢰도: {report.confidence_score*100:.0f}%)</span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                if v_assets:
                    st.markdown("---")
                    st.markdown("##### 🎨 분리된 시각 자산 및 ✂️ 레이아웃·캡션·다각형 수동 보정")
                    clean_date_qa = str(meta_d.get("issue_date") or "unknown_date").replace(".", "-").replace("/", "-")
                    p_num_qa = int(meta_d.get("page_num") or 1)
                    v_g_cols = st.columns(min(3, len(v_assets)))
                    for v_i, v_it in enumerate(v_assets):
                        with v_g_cols[v_i % len(v_g_cols)]:
                            v_id = str(v_it.get("id") or "")
                            v_type_s = str(v_it.get("asset_type") or "photo")
                            is_nukki = (v_it.get("shape_type") == "irregular")
                            real_f = _find_visual_asset_preview_file(out_dir, v_id, v_type_s, clean_date_qa, p_num_qa)
                            if real_f and real_f.exists():
                                if is_nukki:
                                    st.markdown('<div class="checkerboard-box">', unsafe_allow_html=True)
                                    show_image(str(real_f), caption=f"✨ [누끼/투명PNG] {v_id}")
                                    st.markdown('</div>', unsafe_allow_html=True)
                                else:
                                    show_image(str(real_f), caption=f"📷 [{v_type_s}] {v_id}")
                                if v_it.get("caption"):
                                    st.caption(f"**캡션:** {v_it.get('caption')}")

                    # ✂️ 시각 자산 영역·유형·캡션·Polygon 수동 미세 조정 & 재크롭 에디터
                    with st.expander("✂️ 시각 자산(사진/삽화) 영역·캡션·Polygon 수동 보정 & 재크롭"):
                        st.markdown(
                            "<div style='font-size:0.83rem; color:#475569; margin-bottom:12px;'>"
                            "사진 영역, 유형, 캡션 또는 비정형 누끼 다각형 좌표를 수정한 뒤 <b>[선택 자산 즉각 재크롭]</b>을 누르면 "
                            "원본 지면에서 즉시 다시 잘라내어 저장합니다."
                            "</div>",
                            unsafe_allow_html=True,
                        )
                        v_names = [f"[{v.get('id')}] {v.get('asset_type')} (캡션: {str(v.get('caption') or '없음')[:15]})" for v in v_assets]
                        sel_v_idx = st.selectbox("보정할 시각 자산 선택:", range(len(v_assets)), format_func=lambda i: v_names[i], key=f"sel_v_box_{chosen_id}")
                        target_v = v_assets[sel_v_idx]
                        vid_key = str(target_v.get("id") or f"v_{sel_v_idx}")
                        cur_box = target_v.get("box") or {"ymin": 100.0, "xmin": 100.0, "ymax": 300.0, "xmax": 300.0}

                        va_m1, va_m2 = st.columns(2)
                        va_types = ["photo", "illustration", "cartoon", "chart", "other"]
                        cur_vat = target_v.get("asset_type", "photo")
                        with va_m1:
                            new_va_type = st.selectbox(
                                "자산 유형 (asset_type)",
                                options=va_types,
                                index=va_types.index(cur_vat) if cur_vat in va_types else 0,
                                key=f"v_type_{chosen_id}_{vid_key}",
                            )
                        va_shapes = ["rectangle", "irregular"]
                        cur_sh = target_v.get("shape_type", "rectangle")
                        with va_m2:
                            new_va_shape = st.selectbox(
                                "윤곽 형태 (shape_type)",
                                options=va_shapes,
                                index=va_shapes.index(cur_sh) if cur_sh in va_shapes else 0,
                                key=f"v_shape_{chosen_id}_{vid_key}",
                            )

                        new_va_caption = st.text_input(
                            "시각 자산 캡션 (Caption)",
                            value=target_v.get("caption") or "",
                            key=f"v_cap_{chosen_id}_{vid_key}",
                        )

                        b_c1, b_c2, b_c3, b_c4 = st.columns(4)
                        new_ymin = b_c1.number_input("상단 ymin (0~1000)", min_value=0.0, max_value=1000.0, value=float(cur_box.get("ymin", 0.0)), step=5.0, key=f"v_ymin_{chosen_id}_{vid_key}")
                        new_xmin = b_c2.number_input("좌측 xmin (0~1000)", min_value=0.0, max_value=1000.0, value=float(cur_box.get("xmin", 0.0)), step=5.0, key=f"v_xmin_{chosen_id}_{vid_key}")
                        new_ymax = b_c3.number_input("하단 ymax (0~1000)", min_value=0.0, max_value=1000.0, value=float(cur_box.get("ymax", 1000.0)), step=5.0, key=f"v_ymax_{chosen_id}_{vid_key}")
                        new_xmax = b_c4.number_input("우측 xmax (0~1000)", min_value=0.0, max_value=1000.0, value=float(cur_box.get("xmax", 1000.0)), step=5.0, key=f"v_xmax_{chosen_id}_{vid_key}")

                        cur_poly = target_v.get("polygon") or []
                        poly_json_default = json.dumps(cur_poly, ensure_ascii=False) if cur_poly else ""
                        new_poly_str = st.text_area(
                            "Polygon 다각형 좌표 JSON (irregular 누끼 전용, 예: [{\"x\": 100, \"y\": 200}, ...])",
                            value=poly_json_default,
                            height=80,
                            key=f"v_poly_{chosen_id}_{vid_key}",
                        )

                        va_act1, va_act2 = st.columns([3, 1])
                        with va_act1:
                            do_recrop_va = st.button(
                                "✂️ 선택 시각 자산 즉각 재크롭 및 저장하기",
                                type="primary",
                                width="stretch",
                                key=f"btn_recrop_{chosen_id}_{vid_key}",
                            )
                        with va_act2:
                            do_delete_va = st.button(
                                "🗑️ 선택 시각 자산 삭제",
                                width="stretch",
                                key=f"btn_del_va_{chosen_id}_{vid_key}",
                            )

                        if do_recrop_va:
                            try:
                                parsed_poly = None
                                if new_poly_str.strip():
                                    raw_poly = json.loads(new_poly_str)
                                    if not isinstance(raw_poly, list) or (len(raw_poly) > 0 and len(raw_poly) < 3):
                                        raise ValueError("Polygon 좌표는 3개 이상의 [{\"x\": ..., \"y\": ...}] 점 목록이어야 합니다.")
                                    if len(raw_poly) >= 3:
                                        parsed_poly = [Point.model_validate(pt).model_dump() for pt in raw_poly]

                                target_v["asset_type"] = new_va_type
                                target_v["shape_type"] = new_va_shape
                                target_v["caption"] = new_va_caption.strip() or None
                                target_v["box"] = {
                                    "ymin": new_ymin,
                                    "xmin": new_xmin,
                                    "ymax": new_ymax,
                                    "xmax": new_xmax,
                                }
                                target_v["polygon"] = parsed_poly
                                meta_d["visual_assets"][sel_v_idx] = target_v
                                with open(meta_p, "w", encoding="utf-8") as f:
                                    json.dump(meta_d, f, ensure_ascii=False, indent=2)

                                up_page = PageLayoutResult.model_validate(meta_d)
                                page_img = load_page_image_safe(
                                    curr_t.file_path,
                                    curr_t.page_num,
                                    deskew_angle=saved_deskew_angle,
                                )
                                recrop_single_visual_asset(
                                    page_img,
                                    up_page,
                                    str(target_v.get("id")),
                                    out_dir,
                                    padding_ratio=0.0,
                                    auto_trim_text=False,
                                )
                                search_engine.index_page_articles(up_page, out_dir)
                                st.session_state.pop(f"qa_ready_zip_{curr_t.task_id}", None)
                                st.success(f"시각 자산 '{target_v.get('id')}'의 메타·좌표가 업데이트되고 형제 자산은 유지한 채 재크롭되었습니다!")
                                st.rerun()
                            except Exception as re_err:
                                st.error(f"재크롭 실패: {re_err}")

                        if do_delete_va:
                            try:
                                del_id = str(target_v.get("id") or "")
                                up_page_before = PageLayoutResult.model_validate(meta_d)
                                page_img = load_page_image_safe(
                                    curr_t.file_path,
                                    curr_t.page_num,
                                    deskew_angle=saved_deskew_angle,
                                )
                                del_res = delete_single_visual_asset(
                                    up_page_before,
                                    del_id,
                                    out_dir,
                                    image=page_img,
                                )
                                search_engine.index_page_articles(del_res["page_result"], out_dir)
                                st.session_state.pop(f"qa_ready_zip_{curr_t.task_id}", None)
                                st.success(f"시각 자산 '{del_id}'이(가) 형제 자산을 유지한 채 삭제되었습니다.")
                                st.rerun()
                            except Exception as del_err:
                                st.error(f"시각 자산 삭제 실패: {del_err}")


# =============================================================================
# TAB 4: 아카이브 탐색 · 학술 분석 · CMS 배포
# =============================================================================
with tab_dist:
    st.markdown("#### 🏛️ 아카이브 전문 검색 · 학술 텍스트 분석 · CMS 기사 배포")
    st.markdown(
        '<div class="workflow-nav-desc">'
        'FTS5 초고속 전문 검색으로 과거 기사를 찾고, 논문용 워드클라우드·코퍼스 통계 분석, '
        'CMS Webhook 발행 및 정적 웹 아카이브 빌드를 수행합니다.'
        '</div>',
        unsafe_allow_html=True,
    )

    dist_sub1, dist_sub2, dist_sub3, dist_sub4, dist_sub5, dist_sub6 = st.tabs([
        "🔎 기사 전문 검색",
        "🌐 CMS 웹 기사 배포",
        "🚀 정적 웹 아카이브 사이트 빌드",
        "📋 호수 완결성 감사",
        "🔗 지면 간 연계 기사",
        "☁️ 논문용 워드클라우드 · 텍스트 분석",
    ])

    # 서브탭 1: 전문 검색
    with dist_sub1:
        st.markdown("##### 🔎 신문 기사 전문(Full-Text) 검색 엔진")
        st.caption("SQLite FTS5 trigram 가상 테이블과 한자-한글 확장을 통해 수만 건의 기사를 고속 검색합니다.")

        filter_opts = search_engine.get_filter_options()
        cat_choices = ["전체"] + [c for c in filter_opts.get("categories", []) if c != "전체"]
        yr_choices = ["전체"] + [y for y in filter_opts.get("years", []) if y != "전체"]

        s_col1, s_col2, s_col3 = st.columns([3, 1, 1])
        with s_col1:
            search_q = st.text_input("검색어 입력 (예: 총학생회, 總學生會, 심포지엄, 선거)", placeholder="검색할 키워드를 입력하세요...", key="dist_search_q")
        with s_col2:
            search_cat = st.selectbox("기사 분류", cat_choices, index=0, key="dist_search_cat")
        with s_col3:
            search_yr = st.selectbox("발행 연도", yr_choices, index=0, key="dist_search_yr")

        if search_q:
            results = search_engine.search(search_q, category=search_cat, year=search_yr)

            if not results:
                st.markdown(
                    """
                    <div style="text-align:center; padding: 40px 24px; color:#71717a;">
                        <div style="font-weight:600; color:#18181b; font-size:14px; margin-bottom:4px;">조건에 일치하는 기사가 없어요</div>
                        <div style="font-size:13px; color:#71717a;">검색어나 분류, 발행 연도 조건을 변경해 보세요.</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                current_art_id = st.session_state.get("selected_search_art_id")
                current_art_dir = st.session_state.get("selected_search_art_dir")

                matching_current = any(
                    r["article_id"] == current_art_id and r.get("output_dir") == current_art_dir
                    for r in results
                )
                if not matching_current and results:
                    st.session_state["selected_search_art_id"] = results[0]["article_id"]
                    st.session_state["selected_search_art_dir"] = results[0].get("output_dir")

                res_col_list, res_col_detail = st.columns([5, 6], gap="large")

                with res_col_list:
                    st.markdown(f"**검색 결과: 총 {len(results)}건** (기사 클릭 시 우측에 전문 표시)")
                    for idx, r in enumerate(results):
                        is_selected = (
                            r["article_id"] == st.session_state.get("selected_search_art_id")
                            and r.get("output_dir") == st.session_state.get("selected_search_art_dir")
                        )
                        active_cls = " active" if is_selected else ""

                        st.markdown(
                            f"""
                            <div class="search-result-card{active_cls}">
                                <div class="search-result-title">{html.escape(str(r.get('headline') or ''))}</div>
                                <div class="search-result-meta">
                                    <span class="shadcn-badge badge-outline">{html.escape(str(r.get('masthead') or ''))} {html.escape(str(r.get('issue_number') or ''))}</span>
                                    <span class="shadcn-badge badge-secondary">{html.escape(str(r.get('issue_date') or ''))} ({html.escape(str(r.get('page_num') or ''))}면)</span>
                                    <span class="shadcn-badge badge-sky">{html.escape(str(r.get('category') or '일반'))}</span>
                                    <span>✍️ {html.escape(str(r.get('byline') or '기자 미상'))}</span>
                                </div>
                                <div class="search-result-snippet">
                                    {r['highlight_snippet']}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        btn_type = "primary" if is_selected else "secondary"
                        btn_label = "📖 현재 선택된 기사" if is_selected else "👉 기사 전문 및 사진 보기"
                        if st.button(
                            btn_label,
                            key=f"btn_search_art_{idx}_{r['article_id']}",
                            width="stretch",
                            type=btn_type,
                        ):
                            st.session_state["selected_search_art_id"] = r["article_id"]
                            st.session_state["selected_search_art_dir"] = r.get("output_dir")
                            st.rerun()

                        st.markdown("<div style='height: 4px;'></div>", unsafe_allow_html=True)

                with res_col_detail:
                    sel_id = st.session_state.get("selected_search_art_id")
                    sel_dir = st.session_state.get("selected_search_art_dir")
                    detail = search_engine.get_article_details(sel_id, output_dir=sel_dir) if sel_id else None

                    if detail:
                        st.markdown("##### 📰 기사 전문 및 원본 뷰어")
                        safe_det_sub = html.escape(str(detail.get("subtitle") or ""))
                        sub_html = f'<div class="article-detail-subtitle">{safe_det_sub}</div>' if safe_det_sub else ""
                        st.markdown(
                            f"""
                            <div class="article-detail-container">
                                <div class="article-detail-masthead">
                                    <span>📰 <b>{html.escape(str(detail.get('masthead') or '대학신문'))}</b> {html.escape(str(detail.get('issue_number') or ''))}</span>
                                    <span>📅 {html.escape(str(detail.get('issue_date') or ''))} | 📄 {html.escape(str(detail.get('page_num', 1)))}면 | <span class="shadcn-badge badge-sky">{html.escape(str(detail.get('category') or '보도'))}</span></span>
                                </div>
                                <div class="article-detail-title">{html.escape(str(detail.get('headline') or ''))}</div>
                                {sub_html}
                                <div class="article-detail-meta">
                                    <span>✍️ <b>기자/필자:</b> {html.escape(str(detail.get('byline') or '기자 미상'))}</span>
                                    <span>📂 <b>지면 폴더:</b> {html.escape(Path(detail.get('output_dir', '')).name)}</span>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        attached_imgs = detail.get("attached_images", [])
                        if attached_imgs:
                            st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
                            st.markdown("###### 📷 첨부 사진 및 시각 자산")
                            photo_cols = st.columns(min(len(attached_imgs), 2))
                            for p_idx, p_info in enumerate(attached_imgs):
                                with photo_cols[p_idx % len(photo_cols)]:
                                    p_path = Path(p_info["path"])
                                    if p_path.exists():
                                        caption_txt = p_info.get("caption") or f"자산 {p_info['id']} ({p_info['type']})"
                                        st.image(str(p_path), caption=caption_txt, width="stretch")

                        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
                        st.markdown("###### 📝 기사 본문 전문")
                        body_txt = detail.get("body_text", "")
                        if body_txt:
                            st.markdown(
                                f'<div class="article-detail-body">{html.escape(body_txt)}</div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            st.info("기사 본문 텍스트가 비어 있습니다.")

                        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)
                        act_c1, act_c2 = st.columns(2)
                        with act_c1:
                            if st.button("🔍 [지면 검수] 탭에서 원본 지면 확인", key=f"btn_jump_qa_{detail.get('article_id')}", width="stretch"):
                                out_dir_str = detail.get("output_dir", "")
                                out_p = Path(out_dir_str) if out_dir_str else None
                                linked_task = db.find_task_by_output_dir(out_p) if out_p else None
                                if linked_task is None and out_p:
                                    cands, _ = db.query_tasks(search=out_p.name, require_output_dir=True, limit=20)
                                    linked_task = next(
                                        (t for t in cands if t.output_dir and Path(t.output_dir).name == out_p.name),
                                        None,
                                    )
                                if linked_task:
                                    st.session_state["_pending_qa_jump"] = {
                                        "task_id": linked_task.task_id,
                                        "status": linked_task.status,
                                    }
                                    st.session_state["qa_jump_notice"] = (
                                        f"'{out_p.name}' ({linked_task.task_id}) 지면이 선택되었어요. "
                                        "상단 [🔎 AI 교열 · 10배 정밀 검수] 탭에서 바로 확인해 보세요."
                                    )
                                    st.toast(f"🔍 '{out_p.name}' 지면이 검수 탭에 준비되었습니다!", icon="🔍")
                                    st.rerun()
                                elif out_p and out_p.name:
                                    st.info(f"'{out_p.name}' 산출물 폴더는 확인되었으나 DB 작업 레코드와 연결되지 않았어요.")
                        if "qa_jump_notice" in st.session_state:
                            st.success(st.session_state.pop("qa_jump_notice"))

                        with act_c2:
                            art_export_text = (
                                f"[{detail.get('masthead')}] {detail.get('issue_date')} ({detail.get('page_num')}면)\n"
                                f"제목: {detail.get('headline')}\n"
                                f"부제: {detail.get('subtitle', '')}\n"
                                f"기자: {detail.get('byline', '')}\n\n"
                                f"{detail.get('body_text', '')}"
                            )
                            st.download_button(
                                "📥 기사 텍스트 다운로드 (.txt)",
                                data=art_export_text,
                                file_name=f"{detail.get('issue_date')}_{detail.get('article_id')}.txt",
                                mime="text/plain",
                                width="stretch",
                                key=f"dl_txt_{detail.get('article_id')}",
                            )

                        if detail.get("page_overlay_path") and Path(detail["page_overlay_path"]).exists():
                            with st.expander("🗺️ 지면 전체 레이아웃 확인 (Debug Overlay)"):
                                st.image(
                                    detail["page_overlay_path"],
                                    caption=f"{detail.get('issue_date')} {detail.get('page_num')}면 레이아웃",
                                    width="stretch",
                                )
                    else:
                        st.markdown(
                            """
                            <div style="text-align:center; padding: 60px 24px; color:#71717a; border: 2px dashed #e4e4e7; border-radius: 12px;">
                                <div style="font-size:28px; margin-bottom:8px;">📰</div>
                                <div style="font-weight:600; color:#18181b; font-size:15px; margin-bottom:4px;">기사를 선택해 주세요</div>
                                <div style="font-size:13px; color:#71717a;">왼쪽 검색 결과에서 기사를 클릭하면 본문 전문과 첨부 사진이 여기에 표시됩니다.</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
        else:
            st.markdown(
                """
                <div style="text-align:center; padding: 48px 24px; color:#71717a;">
                    <div style="display:inline-flex; align-items:center; justify-content:center; width:48px; height:48px; border-radius:50%; background:#f0f9ff; color:#0284c7; font-size:22px; margin-bottom:12px;">🔍</div>
                    <div style="font-weight:600; color:#18181b; font-size:15px; margin-bottom:4px;">찾으시는 기사 키워드를 입력해 보세요</div>
                    <div style="font-size:13px; color:#71717a;">SQLite FTS5 전문 검색 색인을 통해 표제와 본문, 기자명을 0.05초 만에 검색해요.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")
        if st.button("🔄 전문 검색 색인(FTS5) 전체 재구축하기", key="btn_rebuild_fts"):
            indexed_total = search_engine.index_all_output_pages(settings.dataset_output_dir)
            st.success(f"총 {indexed_total}건의 기사가 전문 검색 색인에 성공적으로 등록되었어요!")

    # 서브탭 2: CMS 배포 & 사진 매칭 + Webhook
    with dist_sub2:
        st.markdown("##### 🌐 뉴스 웹사이트(CMS) 자동 업로드 및 기사-사진 매칭")
        st.caption("기사 본문과 사진의 기하학적 공간 매칭 결과를 검증하고, 실제 웹사이트 렌더링 미리보기와 HTTP Webhook 전송을 실행합니다.")

        cms_f1, cms_f2 = st.columns([2, 1])
        with cms_f1:
            cms_search = st.text_input("배포 대상 지면 검색 (ID·날짜·경로)", value="", placeholder="예: 1988-05-15", key="cms_search_input")
        cms_page_size = 50
        _, cms_total_cnt = db.query_tasks(statuses=["completed", "needs_review"], search=cms_search, require_output_dir=True, limit=1, offset=0)
        cms_total_pages = max(1, (cms_total_cnt + cms_page_size - 1) // cms_page_size)
        if "cms_page_num" in st.session_state:
            st.session_state["cms_page_num"] = max(1, min(int(st.session_state["cms_page_num"]), cms_total_pages))
        with cms_f2:
            cms_page_num = int(
                st.number_input(
                    f"페이지 (총 {cms_total_pages}p / {cms_total_cnt:,}건)",
                    min_value=1,
                    max_value=cms_total_pages,
                    value=1,
                    key="cms_page_num",
                )
            )
        done_pub_t, _ = db.query_tasks(
            statuses=["completed", "needs_review"],
            search=cms_search,
            require_output_dir=True,
            limit=cms_page_size,
            offset=(cms_page_num - 1) * cms_page_size,
        )

        if not done_pub_t:
            st.info("분석 완료된 지면이 없습니다.")
        else:
            c_sel_col1, c_sel_col2 = st.columns([1, 1])
            with c_sel_col1:
                pub_map = {
                    t.task_id: f"[{t.issue_date or '날짜미상'} | {t.page_num or '?'}면] {t.task_id}"
                    for t in done_pub_t
                }
                cms_chosen_id = st.selectbox("지면 선택:", options=list(pub_map.keys()), format_func=lambda k: pub_map[k], key="cms_page_select")

            curr_cms_t = next(t for t in done_pub_t if t.task_id == cms_chosen_id)
            cms_out_dir = Path(curr_cms_t.output_dir)
            cms_meta_p = cms_out_dir / "page_meta.json"

            if cms_meta_p.exists():
                with open(cms_meta_p, "r", encoding="utf-8") as f:
                    cms_meta_dict = json.load(f)
                cms_page_res = PageLayoutResult.model_validate(cms_meta_dict)

                with c_sel_col2:
                    cms_art_opts = [f"[{a.id}] {a.headline[:28]}" for a in cms_page_res.articles]
                    cms_art_idx = st.selectbox("웹 기사 선택:", range(len(cms_page_res.articles)), format_func=lambda i: cms_art_opts[i], key="cms_art_select")

                if cms_page_res.articles:
                    target_cms_art = cms_page_res.articles[cms_art_idx]
                    page_cms_payloads = build_page_cms_payloads(cms_page_res, cms_out_dir)
                    cms_payload = page_cms_payloads[cms_art_idx]
                    featured_asset = cms_payload.featured_media
                    gallery_assets = cms_payload.gallery_media

                    st.markdown("---")
                    cms_prev_c, cms_ops_c = st.columns([1.6, 1])

                    with cms_prev_c:
                        st.markdown("###### 👁️ 웹사이트 실시간 렌더링 미리보기")
                        safe_cms_sub = html.escape(cms_payload.subtitle or "")
                        cms_sub_html = f'<div class="cms-article-subtitle">{safe_cms_sub}</div>' if safe_cms_sub else ""
                        st.markdown(
                            f"""
                            <div class="cms-article-preview">
                                <div style="margin-bottom:12px;">
                                    <span class="shadcn-badge badge-default">{html.escape(target_cms_art.category or '보도')}</span>
                                    <span class="shadcn-badge badge-outline">{html.escape(str(cms_page_res.masthead or ''))} {html.escape(str(cms_page_res.issue_number or ''))}</span>
                                    <span class="shadcn-badge badge-secondary">{html.escape(str(cms_page_res.page_num or ''))}면</span>
                                </div>
                                <h1 class="cms-article-headline">{html.escape(cms_payload.title)}</h1>
                                {cms_sub_html}
                                <div class="cms-article-byline">
                                    <span><b>작성:</b> {html.escape(cms_payload.author)}</span>
                                    <span><b>발행일:</b> {html.escape(cms_payload.date)}</span>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.markdown(cms_payload.content_html, unsafe_allow_html=True)

                    with cms_ops_c:
                        st.markdown("###### 📷 연동 미디어 (CMS Media)")
                        if featured_asset and Path(featured_asset.local_path).exists():
                            show_image(str(featured_asset.local_path), caption=f"[대표 사진] {featured_asset.caption}")
                        for ga in gallery_assets:
                            if Path(ga.local_path).exists():
                                show_image(str(ga.local_path), caption=f"[본문 사진] {ga.caption}")

                        st.markdown("---")
                        st.markdown("###### 🚀 CMS 배포 · ND소프트 이관 · Webhook")
                        st.download_button(
                            label="💾 CMS 업로드 JSON 다운로드",
                            data=cms_payload.model_dump_json(indent=2),
                            file_name=f"{cms_payload.slug}.json",
                            mime="application/json",
                            width='stretch',
                            key="btn_dl_cms_single",
                        )

                        with st.expander("📋 ND소프트 단일 기사 복사 & 패키지(ZIP)", expanded=False):
                            st.caption("ND소프트 웹 에디터 'HTML' 탭에 아래 본문을 그대로 붙여넣으세요 (인라인 CSS + 사진 캡션 포함).")
                            st.code(build_ndsoft_article_html(cms_payload), language="html")
                            st.caption("일반 텍스트 편집기용 (제목·본문·사진 캡션 요약):")
                            st.code(build_ndsoft_article_plain_text(cms_payload), language="text")
                            st.download_button(
                                label="📦 단일 기사 ND소프트 패키지 (HTML+TXT+사진 ZIP)",
                                data=build_ndsoft_single_article_zip(cms_payload),
                                file_name=f"{cms_payload.canonical_id}_ndsoft.zip",
                                mime="application/zip",
                                width="stretch",
                                key=f"btn_dl_ndsoft_single_{cms_payload.canonical_id}",
                            )

                        with st.expander("🗞️ ND소프트 전체 지면 일괄 이관 패키지 (CSV+사진 ZIP)"):
                            nd_enc = st.selectbox("CSV 인코딩", options=["utf-8-sig", "cp949"], index=0, key="ndsoft_bulk_encoding")
                            nd_prefix = st.text_input("이미지 경로 접두사", value="images/", key="ndsoft_bulk_prefix")
                            nd_opt1, nd_opt2 = st.columns(2)
                            nd_comp_only = nd_opt1.checkbox("완료(completed)만", value=False, key="ndsoft_completed_only")
                            nd_footer = nd_opt2.checkbox("하단 출전 표기", value=True, key="ndsoft_include_footer")
                            if st.button("🚀 ND소프트 일괄 이관 패키지 생성", width="stretch", key="btn_ndsoft_bulk_gen"):
                                nd_res = export_ndsoft_bundle(
                                    settings.dataset_output_dir,
                                    media_url_prefix=nd_prefix,
                                    encoding=nd_enc,
                                    completed_only=nd_comp_only,
                                    include_source_footer=nd_footer,
                                    create_zip=True,
                                )
                                st.session_state["ndsoft_last_bundle_res"] = {
                                    "zip_path": str(nd_res.get("zip_path") or ""),
                                    "page_count": nd_res["page_count"],
                                    "article_count": nd_res["article_count"],
                                    "image_count": nd_res["image_count"],
                                    "out_dir": str(nd_res["out_dir"]),
                                }
                            nd_cached = st.session_state.get("ndsoft_last_bundle_res")
                            if nd_cached and nd_cached.get("zip_path") and Path(nd_cached["zip_path"]).is_file():
                                st.success(
                                    f"생성 완료: {nd_cached['page_count']}개 지면 · "
                                    f"{nd_cached['article_count']}건 기사 · {nd_cached['image_count']}개 사진"
                                )
                                with open(nd_cached["zip_path"], "rb") as nzf:
                                    st.download_button(
                                        label="⬇️ ndsoft_export_bundle.zip 다운로드",
                                        data=nzf.read(),
                                        file_name="ndsoft_export_bundle.zip",
                                        mime="application/zip",
                                        width="stretch",
                                        key="btn_dl_ndsoft_bulk_zip",
                                    )

                        if st.button("📦 전체 CMS 벌크 번들 JSON 생성", width='stretch', key="btn_cms_bulk_gen"):
                            bundle_p = export_dataset_cms_bundle(settings.dataset_output_dir)
                            with open(bundle_p, "rb") as bf:
                                st.download_button(
                                    label="⬇️ cms_bulk_upload_payload.json 받기",
                                    data=bf.read(),
                                    file_name="cms_bulk_upload_payload.json",
                                    mime="application/json",
                                    width="stretch",
                                    key="btn_dl_cms_bulk",
                                )

                        with st.expander("📡 CMS HTTP Webhook 실시간 전송"):
                            wh_url = st.text_input("Webhook Endpoint URL", placeholder="https://cms.example.ac.kr/api/articles/webhook", key="cms_webhook_url")
                            wh_token = st.text_input("Bearer 인증 토큰 (선택)", type="password", key="cms_webhook_token")
                            if st.button("🚀 현재 기사 Webhook 전송하기", type="primary", width="stretch", key="btn_send_cms_webhook"):
                                try:
                                    wh_res = send_cms_webhook(cms_payload.model_dump(), webhook_url=wh_url, bearer_token=wh_token or None)
                                    if wh_res["ok"]:
                                        st.success(f"전송 성공! HTTP {wh_res['status_code']}")
                                    else:
                                        st.error(f"Webhook 응답 오류 (HTTP {wh_res['status_code']}): {wh_res['response_text']}")
                                except Exception as wh_err:
                                    st.error(f"Webhook 전송 실패: {wh_err}")

    # 서브탭 3: 정적 웹 아카이브 사이트 빌드
    with dist_sub3:
        st.markdown("##### 🚀 독립형 정적 웹 아카이브 사이트 (Static Web Archive) 원클릭 빌드")
        st.markdown(
            "<div style='font-size:0.88rem; color:#475569; margin-bottom:14px;'>"
            "DB 서버나 백엔드 없이도 학교 홈페이지 서브도메인, GitHub Pages, 대학 도서관 웹서버에 즉시 호스팅 가능한 "
            "<b>모던 반응형 정적 HTML 웹 아카이브(archive_dataset.js 분리 로딩 & 48건 단위 페이징)</b>를 빌드합니다."
            "</div>",
            unsafe_allow_html=True,
        )

        static_out_dir = settings.dataset_output_dir / "static_web_archive"
        s_c1, s_c2 = st.columns([2, 1])
        with s_c1:
            site_name = st.text_input("웹 아카이브 사이트 명칭", value="국립경국대학교 신문사 디지털 아카이브", key="static_site_title_input")
        with s_c2:
            st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
            build_btn = st.button("🔨 정적 아카이브 사이트 지금 빌드하기", type="primary", width="stretch", key="btn_build_static_site")

        if build_btn:
            with st.spinner("전체 기사와 고화질 사진을 통합하여 정적 웹사이트를 생성 중..."):
                try:
                    res_dir = generate_static_archive_website(settings.dataset_output_dir, export_target_dir=static_out_dir, site_title=site_name)
                    st.success(f"정적 웹사이트가 성공적으로 빌드되었습니다! 생성 위치: `{res_dir}`")
                except Exception as b_err:
                    st.error(f"정적 웹사이트 빌드 중 오류 발생: {b_err}")

        if (static_out_dir / "index.html").exists():
            st.markdown("---")
            st.markdown("###### 🌐 빌드된 정적 웹 아카이브 미리보기 및 패키징")
            st.caption(f"HTML 파일 위치: `{static_out_dir / 'index.html'}`")

            p_c1, p_c2 = st.columns(2)
            with p_c1:
                static_zip = settings.dataset_output_dir / "static_web_archive.zip"
                if st.button("📦 호스팅용 정적 웹사이트 ZIP 생성/갱신", width="stretch", key="btn_make_static_zip"):
                    with st.spinner("정적 웹사이트 전체를 ZIP으로 패키징 중..."):
                        with zipfile.ZipFile(static_zip, "w", zipfile.ZIP_DEFLATED) as sz:
                            for f_item in static_out_dir.rglob("*"):
                                if f_item.is_file():
                                    sz.write(f_item, arcname=str(f_item.relative_to(static_out_dir)))
                        st.session_state["static_zip_ready"] = True
                    st.success(f"ZIP 패키지가 준비되었어요 ({static_zip.stat().st_size / (1024*1024):.1f} MB).")
                if st.session_state.get("static_zip_ready") and static_zip.exists():
                    with open(static_zip, "rb") as zf:
                        st.download_button(
                            label="⬇️ newspaper_static_web_archive.zip 다운로드",
                            data=zf.read(),
                            file_name="newspaper_static_web_archive.zip",
                            mime="application/zip",
                            width="stretch",
                            key="btn_dl_static_zip",
                        )
            with p_c2:
                st.info("💡 다운로드한 ZIP 파일을 압축 해제한 뒤 `index.html`을 더블클릭하면 오프라인 브라우저에서도 즉시 열람할 수 있습니다.")

    # 서브탭 4: 호수 완결성 감사
    with dist_sub4:
        st.markdown("##### 📋 호수별 지면 완결성 및 콘텐츠 품질 정밀 감사")
        st.caption("호수별 빠진 면, 날짜 불일치와 함께 빈 본문 기사, `[판독불가]` 잔존, 누락 시각 자산 파일까지 일괄 진단합니다.")

        if st.button("🔄 아카이브 호수 완결성 정밀 감사 실행", type="primary", key="btn_run_audit_dist"):
            with st.spinner("전체 호수 지면 완결성 및 콘텐츠 품질 감사 중..."):
                reports = audit_archive_issues(settings.dataset_output_dir)
            st.session_state["audit_reports"] = reports

        audit_reports = st.session_state.get("audit_reports")
        if audit_reports is None:
            st.info("상단의 **[🔄 아카이브 호수 완결성 정밀 감사 실행]** 버튼을 눌러 호수별 누락·품질 검사를 시작해 보세요.")
        elif not audit_reports:
            st.info("현재 산출물 폴더에 생성된 지면이 없습니다.")
        else:
            total_issues = len(audit_reports)
            complete_issues = len([r for r in audit_reports if r.is_complete])
            incomplete_issues = total_issues - complete_issues
            total_unreadable = sum(getattr(r, "unreadable_marker_count", 0) for r in audit_reports)
            total_missing_assets = sum(getattr(r, "missing_asset_files_count", 0) for r in audit_reports)

            au_c1, au_c2, au_c3, au_c4 = st.columns(4)
            au_c1.metric("총 발행 호수", f"{total_issues}개 호수")
            au_c2.metric("면 완결 호수", f"{complete_issues}개")
            au_c3.metric("면 누락/불일치", f"{incomplete_issues}개")
            au_c4.metric("[판독불가] / 누락자산", f"{total_unreadable} / {total_missing_assets}")

            st.markdown("---")
            for r in audit_reports:
                icon = "✅" if (r.is_complete and not r.quality_warnings) else "⚠️"
                status_text = "완결" if r.is_complete else "누락 지면 발생"
                if r.is_complete and r.quality_warnings:
                    status_text = "완결 (품질 경고 있음)"
                with st.expander(f"{icon} [{r.issue_identifier}] {status_text} (수집: {len(r.pages_list)}면, 기사: {r.total_articles}개)"):
                    st.markdown(f"**제호:** `{r.masthead or '-'}` | **발행일:** `{r.issue_date or '-'}` | **호수:** `{r.issue_number or '-'}`")
                    st.markdown(f"**수집된 지면 목록:** `{r.pages_list}`")
                    if r.missing_pages:
                        st.error(f"❌ **누락된 지면:** `{r.missing_pages}` (1~{max(r.pages_list) if r.pages_list else 1}면 중 빠짐)")
                    if r.has_date_mismatch:
                        st.warning(f"⚠️ **지면 간 날짜 불일치:** `{r.date_mismatches}`")
                    if r.quality_warnings:
                        st.warning("⚠️ **콘텐츠 품질 경고:** " + " · ".join(r.quality_warnings))

    # 서브탭 5: 지면 간 연계 기사 병합 및 검수 확인
    with dist_sub5:
        st.markdown("##### 🔗 지면 간 연속 기사 자동 탐색 및 검수 확인 (Cross-page Story Merger & Verifier)")
        st.caption(
            "1면에서 다음 면으로 이어지는 기사를 발행일·면수·제호·호수 교차 검증으로 통합합니다. "
            "오매칭을 삭제하면 차단 목록(`suppressed_links.json`)에 영구 기록되어 재탐색 시 다시 묶이지 않습니다."
        )

        merged_dir = settings.dataset_output_dir / "merged_stories"
        audit_report_file = merged_dir / "continuity_audit_report.json"
        existing_merged = list(merged_dir.glob("*.txt")) if merged_dir.exists() else []

        audit_data = {}
        if audit_report_file.exists():
            try:
                with open(audit_report_file, "r", encoding="utf-8") as af:
                    audit_data = json.load(af)
            except Exception:
                pass

        verified_cnt = audit_data.get("verified_high_count", len(existing_merged))
        need_conf_cnt = audit_data.get("needs_confirmation_count", 0)

        c_stat1, c_stat2, c_stat3 = st.columns(3)
        c_stat1.metric("총 연계 기사", f"{len(existing_merged)}건")
        c_stat2.metric("🟢 안전 자동 승인", f"{verified_cnt}건")
        c_stat3.metric("⚠️ 검수 확인 권장", f"{need_conf_cnt}건")

        if existing_merged:
            raw_records = [r for r in audit_data.get("records", []) if isinstance(r, dict)]
            records_by_filename = {
                Path(str(r.get("file_path"))).name: r
                for r in raw_records
                if r.get("file_path")
            }
            records_map = {r.get("headline"): r for r in raw_records if r.get("headline")}

            st.markdown("---")
            st.markdown("###### 📋 연계 기사 매칭 상세 목록 및 검수 상태")

            for mf in existing_merged:
                rec = records_by_filename.get(mf.name)
                if rec is None:
                    for k, v in records_map.items():
                        safe_k = sanitize_filename(str(k), max_len=25)
                        if (k and k in mf.stem) or (safe_k and safe_k in mf.stem):
                            rec = v
                            break

                conf_score = rec.get("confidence_score", 0.90) if rec else 0.90
                status_val = rec.get("status", "verified_high") if rec else "verified_high"
                match_reason = rec.get("match_reason", "지면 연결 표제 및 번호 일치") if rec else "지면 연결 표제 및 번호 일치"

                if status_val == "needs_confirmation" or conf_score < 0.85:
                    badge_html = f'<span class="shadcn-badge badge-warning">⚠️ 검수 확인 필요 (신뢰도 {conf_score*100:.0f}%)</span>'
                else:
                    badge_html = f'<span class="shadcn-badge badge-success">✅ 높은 신뢰도 (신뢰도 {conf_score*100:.0f}%)</span>'

                with st.expander(f"📖 {mf.stem}"):
                    st.markdown(f"**검수 상태:** {badge_html} &nbsp;|&nbsp; **사유:** `{match_reason}`", unsafe_allow_html=True)
                    if rec:
                        st.caption(f"출발 기사: `[{rec.get('from_page')}면] {rec.get('headline')}` ➔ 대상 기사: `[{rec.get('to_page')}면] {rec.get('target_headline')}`")
                    st.caption(f"파일 경로: `{mf}`")

                    try:
                        with open(mf, "r", encoding="utf-8") as f:
                            content_txt = f.read()
                        st.text_area("통합 본문 내용", value=content_txt, height=220, key=f"txt_preview_{mf.stem}")
                    except Exception as e:
                        st.error(f"파일 읽기 오류: {e}")

                    del_col1, del_col2 = st.columns([4, 1])
                    with del_col2:
                        if st.button("🗑️ 잘못된 연계 분리(삭제)", key=f"del_merged_{mf.stem}", help="통합본 파일을 삭제하고 재실행 시 다시 생성되지 않도록 차단합니다."):
                            try:
                                if rec:
                                    l_key = rec.get("link_key") or make_continuity_link_key(
                                        rec.get("date"),
                                        rec.get("from_page"),
                                        rec.get("from_article_id"),
                                        rec.get("to_page"),
                                        rec.get("to_article_id"),
                                    )
                                    suppress_continuity_link(settings.dataset_output_dir, l_key)
                                mf.unlink()
                                st.toast(f"'{mf.name}' 연계가 삭제 및 차단 목록에 등록되었습니다.")
                                st.rerun()
                            except Exception as ex:
                                st.error(f"삭제 실패: {ex}")
        else:
            st.info("현재 아카이브에 지면 간 연속 기사(예: '3면에 계속')가 아직 감지되지 않았습니다.")

        st.markdown("---")
        if st.button("🔗 전체 아카이브에서 연계 기사 정밀 재탐색 및 안전 재결합", key="btn_run_merger_dist", type="primary"):
            with st.spinner("지면 간 양방향 번호 일치·제호·표제 유사도를 정밀 검증 중..."):
                merged_list = find_and_merge_continued_articles(settings.dataset_output_dir)
            if merged_list:
                st.success(f"총 {len(merged_list)}건의 지면 간 연계 기사가 검증·병합되었습니다! (감사 보고서 자동 갱신)")
                st.rerun()
            else:
                st.info("지면 간 연결(continuation) 설정이 포함된 기사 쌍이 없습니다.")

    # 서브탭 6: 학술 논문용 정밀 워드클라우드 & 코퍼스 텍스트 분석 스튜디오
    with dist_sub6:
        st.markdown("##### ☁️ 학술 연구·논문 출판용 워드클라우드 & 코퍼스 텍스트 분석 스튜디오")
        st.caption(
            "한자·한글 이중 집계 방지, 조사/어미 정제, 사용자 합성어·동의어 사전, TF/DF/TF-IDF/Log-Odds(Monroe et al., 2008) 가중치, "
            "300~600 DPI PNG·벡터 SVG·UTF-8-SIG 빈도 CSV·재현성 JSON·연구방법론 초안 ZIP을 생성합니다."
        )

        wc_include_standalone = st.checkbox(
            "코퍼스에 독립 요소(광고·공고 등 standalone_contents)도 포함",
            value=False,
            key="wc_include_standalone",
        )
        wc_docs_all = _load_archive_docs_cached(
            str(settings.dataset_output_dir.resolve()),
            wc_include_standalone,
        )

        avail_years = sorted({d.year for d in wc_docs_all if d.year}, reverse=True)
        avail_cats = sorted({(d.category or "일반") for d in wc_docs_all})
        avail_pages = sorted({d.page_num for d in wc_docs_all if d.page_num is not None})
        avail_mastheads = sorted({d.masthead for d in wc_docs_all if d.masthead})

        if not wc_docs_all:
            st.info("현재 `output_dataset`에 분석 가능한 지면(`page_meta.json`)이 없습니다. 지면 분석 후 바로 학술 워드클라우드를 생성할 수 있습니다.")
        else:
            st.markdown(
                f'<div style="margin-bottom:10px;"><span class="shadcn-badge badge-sky">로드된 코퍼스 문서: {len(wc_docs_all):,}건</span> '
                f'<span class="shadcn-badge badge-outline">Kiwi 형태소: {"사용 가능" if KIWI_AVAILABLE else "내장 한국어 정밀 토크나이저"}</span></div>',
                unsafe_allow_html=True,
            )

        with st.expander("1️⃣ 코퍼스 필터링 & 대상 필드·가중치 기준", expanded=True):
            wc_f1, wc_f2, wc_f3, wc_f4 = st.columns(4)
            with wc_f1:
                wc_date_from = st.text_input("시작일 (YYYY-MM-DD)", value="", placeholder="예: 1980-01-01", key="wc_date_from")
            with wc_f2:
                wc_date_to = st.text_input("종료일 (YYYY-MM-DD)", value="", placeholder="예: 1994-12-31", key="wc_date_to")
            with wc_f3:
                wc_qa_status = st.selectbox(
                    "QA 검수 상태 기준",
                    options=["all", "completed_only", "completed_and_review"],
                    format_func=lambda x: {
                        "all": "전체 문서 (all)",
                        "completed_only": "최종 승인(completed)만",
                        "completed_and_review": "완료+검수대기(completed & review)",
                    }[x],
                    index=0,
                    key="wc_qa_status",
                )
            with wc_f4:
                wc_text_dir = st.selectbox(
                    "조판 방향 필터",
                    options=["all", "horizontal", "vertical"],
                    format_func=lambda x: {"all": "전체", "horizontal": "가로쓰기만", "vertical": "세로쓰기(종서)만"}[x],
                    index=0,
                    key="wc_text_dir",
                )

            wc_m1, wc_m2, wc_m3, wc_m4 = st.columns(4)
            with wc_m1:
                wc_years = st.multiselect("연도 선택 (비우면 전체)", options=avail_years, key="wc_years")
            with wc_m2:
                wc_cats = st.multiselect("기사 분류 선택 (비우면 전체)", options=avail_cats, key="wc_cats")
            with wc_m3:
                wc_pages = st.multiselect("면 번호 선택 (비우면 전체)", options=avail_pages, key="wc_pages")
            with wc_m4:
                wc_mastheads = st.multiselect("제호명 선택 (비우면 전체)", options=avail_mastheads, key="wc_mastheads")

            st.markdown("**분석 포함 필드 및 필드별 가중치**")
            fld_c1, fld_c2, fld_c3, fld_c4 = st.columns(4)
            with fld_c1:
                wc_inc_hl = st.checkbox("표제 (Headline)", value=True, key="wc_inc_hl")
                wc_w_hl = st.number_input("표제 가중치", min_value=0.0, max_value=10.0, value=2.0, step=0.5, key="wc_w_hl")
            with fld_c2:
                wc_inc_sub = st.checkbox("부제 (Subtitle)", value=True, key="wc_inc_sub")
                wc_w_sub = st.number_input("부제 가중치", min_value=0.0, max_value=10.0, value=1.5, step=0.5, key="wc_w_sub")
            with fld_c3:
                wc_inc_body = st.checkbox("본문 (Body)", value=True, key="wc_inc_body")
                wc_w_body = st.number_input("본문 가중치", min_value=0.0, max_value=10.0, value=1.0, step=0.5, key="wc_w_body")
            with fld_c4:
                wc_inc_cap = st.checkbox("사진 캡션 (Caption)", value=False, key="wc_inc_cap")
                wc_w_cap = st.number_input("캡션 가중치", min_value=0.0, max_value=10.0, value=1.0, step=0.5, key="wc_w_cap")

        with st.expander("2️⃣ 언어학적 전처리 · 한자 처리 · 불용어/합성어/동의어 사전", expanded=True):
            lp1, lp2, lp3, lp4 = st.columns(4)
            with lp1:
                wc_tok_mode = st.selectbox(
                    "토크나이저 엔진",
                    options=["auto", "builtin_korean", "kiwi", "whitespace"],
                    format_func=lambda x: {
                        "auto": "자동 (Kiwi 있으면 Kiwi / 내장 한국어)",
                        "builtin_korean": "내장 한국어·한자 정밀 분리기",
                        "kiwi": "Kiwi 형태소 분석기 (명사/한자/외래어)",
                        "whitespace": "어절(공백) 기준 단순 분리",
                    }[x],
                    key="wc_tok_mode",
                )
            with lp2:
                wc_hanja_mode = st.selectbox(
                    "한자·한글 병기 처리 기준",
                    options=["hangul_unified", "keep_paired", "hanja_only", "hangul_only_drop_hanja"],
                    format_func=lambda x: {
                        "hangul_unified": "한글 단일 통합 (이중 집계 차단 · 권장)",
                        "keep_paired": "병기 원형 유지 (總學生會(총학생회))",
                        "hanja_only": "순수 한자어만 추출 (總學生會)",
                        "hangul_only_drop_hanja": "병기 독음만 유지·독립 한자 제외",
                    }[x],
                    key="wc_hanja_mode",
                )
            with lp3:
                wc_ngram = st.selectbox(
                    "N-gram 단위",
                    options=["unigram", "bigram", "unigram_bigram"],
                    format_func=lambda x: {
                        "unigram": "단일어 (1-gram)",
                        "bigram": "연속 2어절 바이그램 (2-gram)",
                        "unigram_bigram": "1-gram + 2-gram 결합",
                    }[x],
                    key="wc_ngram",
                )
            with lp4:
                wc_min_bi_tf = st.number_input("2-gram 최소 출현 빈도", min_value=1, max_value=50, value=2, key="wc_min_bi_tf")

            ck1, ck2, ck3, ck4, ck5 = st.columns(5)
            with ck1:
                wc_strip_josa = st.checkbox("한국어 조사/어미 제거", value=True, key="wc_strip_josa")
            with ck2:
                wc_excl_unread = st.checkbox("[판독불가]·자모 제외", value=True, key="wc_excl_unread")
            with ck3:
                wc_inc_num = st.checkbox("숫자 토큰 포함", value=False, key="wc_inc_num")
            with ck4:
                wc_inc_eng = st.checkbox("영문 토큰 포함", value=True, key="wc_inc_eng")
            with ck5:
                wc_use_def_stop = st.checkbox("기본 신문 불용어 적용", value=True, key="wc_use_def_stop")

            ln1, ln2 = st.columns(2)
            with ln1:
                wc_min_len = st.slider("최소 단어 글자 수", min_value=1, max_value=6, value=2, key="wc_min_len")
            with ln2:
                wc_max_len = st.slider("최대 단어 글자 수", min_value=4, max_value=40, value=20, key="wc_max_len")

            dict_c1, dict_c2, dict_c3 = st.columns(3)
            with dict_c1:
                wc_custom_stops_raw = st.text_area(
                    "사용자 불용어 (쉼표 또는 줄바꿈 구분)",
                    value="",
                    height=100,
                    placeholder="예: 본교, 학생처, 경우, 관련",
                    key="wc_custom_stops",
                )
            with dict_c2:
                wc_user_dict_raw = st.text_area(
                    "사용자 합성어/고유명사 보호 사전 (줄바꿈 구분)",
                    value="",
                    height=100,
                    placeholder="예:\n6월 민주항쟁\n동아리 연합회\n국립경국대학교",
                    key="wc_user_dict",
                )
            with dict_c3:
                wc_synonym_raw = st.text_area(
                    "동의어/이표기 통일 사전 (원형=통일어)",
                    value="",
                    height=100,
                    placeholder="예:\n총학=총학생회\n안동대=국립경국대학교",
                    key="wc_synonym_map",
                )

        with st.expander("3️⃣ 통계 가중치·컷오프 및 논문 출판 시각화·재현성 규격", expanded=True):
            st1, st2, st3, st4, st5 = st.columns(5)
            with st1:
                wc_weighting = st.selectbox(
                    "핵심어 통계 가중치",
                    options=["tfidf", "tf", "df", "log_odds"],
                    format_func=lambda x: {
                        "tfidf": "가중 TF-IDF (학술 기본)",
                        "tf": "단어 빈도 (TF)",
                        "df": "문서 빈도 (DF)",
                        "log_odds": "Log-Odds Ratio z-score (비교)",
                    }[x],
                    key="wc_weighting",
                )
            with st2:
                wc_min_tf = st.number_input("최소 총 출현 (min_tf)", min_value=1, max_value=200, value=2, key="wc_min_tf")
            with st3:
                wc_min_df = st.number_input("최소 문서 수 (min_df)", min_value=1, max_value=200, value=1, key="wc_min_df")
            with st4:
                wc_max_df_ratio = st.slider("최대 문서 비율 (max_df_ratio)", min_value=0.10, max_value=1.00, value=0.85, step=0.05, key="wc_max_df_ratio")
            with st5:
                wc_max_words = st.number_input("표시 최대 단어 수", min_value=10, max_value=300, value=100, step=10, key="wc_max_words")

            sc1, sc2, sc3, sc4 = st.columns(4)
            with sc1:
                wc_scaling = st.selectbox(
                    "점수 크기 변환 함수",
                    options=["sqrt", "linear", "log"],
                    format_func=lambda x: {"sqrt": "제곱근(sqrt · 균형)", "linear": "선형(linear)", "log": "로그(log · 꼬리 강조)"}[x],
                    key="wc_scaling",
                )
            with sc2:
                wc_rel_scaling = st.slider("순위 대비 점수 비중 (relative_scaling)", min_value=0.0, max_value=1.0, value=0.5, step=0.1, key="wc_rel_scaling")
            with sc3:
                wc_log_odds_alpha = st.number_input("Log-Odds Dirichlet Alpha", min_value=0.001, max_value=5.0, value=0.01, step=0.01, format="%.3f", key="wc_log_odds_alpha")
            with sc4:
                wc_seed = st.number_input("재현성 시드 (random_seed)", min_value=0, max_value=999999, value=42, key="wc_seed")

            fonts_avail = discover_korean_fonts()
            font_opts = {f["path"]: f["name"] for f in fonts_avail}
            default_font_keys = list(font_opts.keys())

            _WC_RES_MAP = {
                "학술 저널 가로형 (2000×1300)": (2000, 1300),
                "고해상도 포스터 (2800×1800)": (2800, 1800),
                "정사각형 1단 (1600×1600)": (1600, 1600),
            }

            def _sync_wc_preset_dims() -> None:
                chosen_p = st.session_state.get("wc_res_preset")
                if chosen_p in _WC_RES_MAP:
                    w_v, h_v = _WC_RES_MAP[chosen_p]
                    st.session_state["wc_width"] = w_v
                    st.session_state["wc_height"] = h_v

            vs1, vs2, vs3, vs4 = st.columns(4)
            with vs1:
                wc_res_preset = st.selectbox(
                    "출판 해상도 프리셋",
                    options=["학술 저널 가로형 (2000×1300)", "고해상도 포스터 (2800×1800)", "정사각형 1단 (1600×1600)", "사용자 지정"],
                    key="wc_res_preset",
                    on_change=_sync_wc_preset_dims,
                )
            with vs2:
                wc_w_default, wc_h_default = _WC_RES_MAP.get(wc_res_preset, (2000, 1300))
                wc_width = st.number_input("가로 px", min_value=600, max_value=4800, value=wc_w_default, step=100, key="wc_width")
            with vs3:
                wc_height = st.number_input("세로 px", min_value=400, max_value=3600, value=wc_h_default, step=100, key="wc_height")
            with vs4:
                wc_dpi = st.selectbox("출력 PNG DPI", options=[150, 300, 600], index=1, key="wc_dpi")

            st_v1, st_v2, st_v3, st_v4 = st.columns(4)
            with st_v1:
                wc_font_path = st.selectbox(
                    "글꼴 (한국어/한자)",
                    options=default_font_keys if default_font_keys else [""],
                    format_func=lambda p: font_opts.get(p, "기본 폰트"),
                    key="wc_font_path",
                )
            with st_v2:
                wc_palette = st.selectbox(
                    "논문 컬러 팔레트",
                    options=list(COLOR_PALETTES.keys()),
                    format_func=lambda x: {
                        "academic_navy": "학술 네이비 (Academic Navy)",
                        "grayscale_print": "흑백 인쇄용 그레이스케일 (Grayscale Print)",
                        "okabe_ito": "색각이상 안전 (Okabe-Ito)",
                        "editorial_crimson": "편집국 크림슨 (Crimson & Slate)",
                        "archival_sepia": "고문서 세피아 (Archival Sepia)",
                        "viridis_safe": "과학 시각화 (Viridis Safe)",
                        "single_color_ramp": "단일색 농담 (Single Color Ramp)",
                    }[x],
                    key="wc_palette",
                )
            with st_v3:
                wc_mask_shape = st.selectbox(
                    "캔버스 마스크 모양",
                    options=["rectangle", "ellipse", "rounded_rect", "diamond"],
                    format_func=lambda x: {"rectangle": "직사각형", "ellipse": "타원형(Ellipse)", "rounded_rect": "둥근 사각형", "diamond": "마름모"}[x],
                    key="wc_mask_shape",
                )
            with st_v4:
                wc_bg_choice = st.selectbox(
                    "배경 색상",
                    options=["#FFFFFF", "#FAF8F4", "transparent"],
                    format_func=lambda x: {"#FFFFFF": "순백색 (#FFFFFF)", "#FAF8F4": "신문지 아이보리 (#FAF8F4)", "transparent": "투명 배경 (Transparent RGBA)"}[x],
                    key="wc_bg_choice",
                )

            st_f1, st_f2, st_f3, st_f4 = st.columns(4)
            with st_f1:
                wc_pref_horiz = st.slider("가로 배치 비율", min_value=0.5, max_value=1.0, value=1.0, step=0.1, key="wc_pref_horiz")
            with st_f2:
                wc_min_fs = st.number_input("최소 글꼴 크기(px)", min_value=8, max_value=60, value=16, key="wc_min_fs")
            with st_f3:
                wc_max_fs = st.number_input("최대 글꼴 크기(px)", min_value=40, max_value=300, value=150, key="wc_max_fs")
            with st_f4:
                wc_single_hex = st.color_picker("단일색 팔레트 기준색", value="#1E3A5F", key="wc_single_hex")

            wc_custom_mask_file = st.file_uploader(
                "커스텀 마스크 이미지 업로드 (선택: 투명 PNG 또는 실루엣 이미지)",
                type=["png", "jpg", "jpeg"],
                key="wc_custom_mask_file",
            )

        if st.button("☁️ 연구용 워드클라우드 & 통계 패키지 생성하기", type="primary", width="stretch", key="btn_generate_wc"):
            if not wc_docs_all:
                st.error("분석할 기사가 없습니다. 먼저 신문 지면을 1건 이상 처리해 주세요.")
            else:
                parsed_stops = [s.strip() for s in re.split(r"[,\n]+", wc_custom_stops_raw) if s.strip()]
                parsed_udict = [u.strip() for u in re.split(r"[\n]+", wc_user_dict_raw) if u.strip()]
                parsed_syn: Dict[str, str] = {}
                for line in wc_synonym_raw.splitlines():
                    if "=" in line:
                        k, v = line.split("=", 1)
                        if k.strip() and v.strip():
                            parsed_syn[k.strip()] = v.strip()

                wc_cfg = WordCloudConfig(
                    date_from=wc_date_from.strip() or None,
                    date_to=wc_date_to.strip() or None,
                    years=wc_years,
                    categories=wc_cats,
                    page_nums=wc_pages,
                    mastheads=wc_mastheads,
                    qa_status_filter=wc_qa_status,
                    text_direction_filter=wc_text_dir,
                    include_headline=wc_inc_hl,
                    headline_weight=float(wc_w_hl),
                    include_subtitle=wc_inc_sub,
                    subtitle_weight=float(wc_w_sub),
                    include_body=wc_inc_body,
                    body_weight=float(wc_w_body),
                    include_caption=wc_inc_cap,
                    caption_weight=float(wc_w_cap),
                    include_standalone=wc_include_standalone,
                    tokenizer_mode=wc_tok_mode,
                    hanja_mode=wc_hanja_mode,
                    strip_korean_particles=wc_strip_josa,
                    exclude_unreadable_markers=wc_excl_unread,
                    include_numbers=wc_inc_num,
                    include_english=wc_inc_eng,
                    min_word_len=int(wc_min_len),
                    max_word_len=int(wc_max_len),
                    ngram_mode=wc_ngram,
                    min_bigram_tf=int(wc_min_bi_tf),
                    use_default_stopwords=wc_use_def_stop,
                    custom_stopwords=parsed_stops,
                    user_dict=parsed_udict,
                    synonym_map=parsed_syn,
                    weighting=wc_weighting,
                    log_odds_prior_alpha=float(wc_log_odds_alpha),
                    min_tf=int(wc_min_tf),
                    min_df=int(wc_min_df),
                    max_df_ratio=float(wc_max_df_ratio),
                    max_words=int(wc_max_words),
                    score_scaling=wc_scaling,
                    relative_scaling=float(wc_rel_scaling),
                    width=int(wc_width),
                    height=int(wc_height),
                    dpi=int(wc_dpi),
                    mask_shape=wc_mask_shape,
                    prefer_horizontal=float(wc_pref_horiz),
                    min_font_size=int(wc_min_fs),
                    max_font_size=int(wc_max_fs),
                    font_path=wc_font_path or None,
                    color_palette=wc_palette,
                    single_color_hex=wc_single_hex,
                    background_color=wc_bg_choice,
                    random_seed=int(wc_seed),
                )
                mask_bytes = wc_custom_mask_file.getvalue() if wc_custom_mask_file is not None else None
                try:
                    with st.spinner("코퍼스 통계 산출 및 고해상도 PNG·벡터 SVG 렌더링 중..."):
                        wc_res = generate_wordcloud_from_config(wc_docs_all, wc_cfg, custom_mask_bytes=mask_bytes)
                    st.session_state["wc_last_result"] = wc_res
                    st.success("논문 출판용 워드클라우드와 재현성 패키지가 생성되었습니다!")
                except Exception as wc_err:
                    st.error(f"워드클라우드 생성 실패: {wc_err}")

        wc_res = st.session_state.get("wc_last_result")
        if wc_res is not None:
            csum = wc_res.corpus_summary
            st.markdown("---")
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("분석 대상 문서", f"{csum.get('filtered_docs', 0):,}건", f"전체 {csum.get('total_archive_docs', 0):,}건 중")
            k2.metric("추출 유효 토큰", f"{csum.get('total_tokens', 0):,}개")
            k3.metric("선정 핵심어", f"{csum.get('selected_terms_count', 0)}개", f"후보 {csum.get('unique_terms_before_cutoff', 0):,}개 중")
            k4.metric("토크나이저", str(csum.get("tokenizer_effective", "-")))

            st.image(wc_res.png_bytes, caption=f"학술 연구용 워드클라우드 ({wc_res.config.width}×{wc_res.config.height}px, {wc_res.config.dpi} DPI, 가중치: {wc_res.config.weighting})", width="stretch")

            dl_c1, dl_c2, dl_c3, dl_c4, dl_c5 = st.columns(5)
            with dl_c1:
                st.download_button(
                    f"🖼️ PNG ({wc_res.config.dpi} DPI)",
                    data=wc_res.png_bytes,
                    file_name=f"wordcloud_{wc_res.config.dpi}dpi.png",
                    mime="image/png",
                    width="stretch",
                    key="wc_dl_png",
                )
            with dl_c2:
                st.download_button(
                    "📐 벡터 SVG",
                    data=wc_res.svg_content.encode("utf-8"),
                    file_name="wordcloud_vector.svg",
                    mime="image/svg+xml",
                    width="stretch",
                    key="wc_dl_svg",
                )
            with dl_c3:
                st.download_button(
                    "📊 빈도 통계 CSV",
                    data=wc_res.to_csv_bytes(),
                    file_name="word_frequencies.csv",
                    mime="text/csv",
                    width="stretch",
                    key="wc_dl_csv",
                )
            with dl_c4:
                st.download_button(
                    "⚙️ 재현성 JSON",
                    data=wc_res.to_reproducibility_json().encode("utf-8"),
                    file_name="reproducibility_config.json",
                    mime="application/json",
                    width="stretch",
                    key="wc_dl_json",
                )
            with dl_c5:
                st.download_button(
                    "📦 통합 패키지 ZIP",
                    data=wc_res.export_publication_zip(),
                    file_name="wordcloud_publication_bundle.zip",
                    mime="application/zip",
                    type="primary",
                    width="stretch",
                    key="wc_dl_zip",
                )

            with st.expander("📊 상위 키워드 정량 통계표 (TF · DF · TF-IDF · Log-Odds z-score)", expanded=True):
                stat_rows = [
                    {
                        "순위": ts.rank,
                        "키워드": ts.term,
                        "선정 점수": round(ts.score, 4),
                        "원빈도(TF)": ts.tf,
                        "가중 TF": round(ts.weighted_tf, 2),
                        "문서 수(DF)": ts.df,
                        "문서 비율(%)": round(ts.df_ratio * 100.0, 2),
                        "TF-IDF": round(ts.tfidf, 3),
                        "Log-Odds z": round(ts.log_odds_z, 3),
                        "주요 등장 표제": " | ".join(ts.sample_headlines[:2]),
                    }
                    for ts in wc_res.term_stats
                ]
                st.dataframe(stat_rows, width="stretch")

            st.text_area(
                "📝 논문 연구방법론(Methodology) 자동 기술 초안 (복사하여 논문에 활용 가능)",
                value=wc_res.methodology_note_ko,
                height=160,
                key="wc_method_note_preview",
            )


# =============================================================================
# TAB 5: 데이터 관리 및 상태 변경/초기화 (Data Management & Reset)
# =============================================================================
with tab_manage:
    st.markdown("#### 🛠️ 아카이브 데이터 관리 · 상태 임의 변경 및 초기화")
    st.markdown(
        '<div class="workflow-nav-desc">'
        '데이터베이스의 개별 또는 전체 작업에 대해 상태(대기, 완료, 검수필요 등)를 임의로 변경하거나, '
        '실패/중단 작업을 안전하게 초기화하고 산출물 또는 큐 레코드를 영구 삭제할 수 있습니다.'
        '</div>',
        unsafe_allow_html=True,
    )

    if "manage_toast" in st.session_state:
        st.success(st.session_state.pop("manage_toast"))

    manage_sub1, manage_sub2, manage_sub3 = st.tabs([
        "✏️ 개별 작업 임의 편집 · 상태 변경",
        "🔄 배치 상태 일괄 재설정",
        "🗑️ 선택 삭제 및 전체 데이터베이스 초기화",
    ])

    # 서브탭 1: 개별 작업 조회 및 상태/메타데이터 임의 수정
    with manage_sub1:
        st.markdown("##### ✏️ 개별 지면 작업 상태 및 메타데이터 임의 변경")
        mg_c1, mg_c2, mg_c3 = st.columns([2, 1, 1])
        with mg_c1:
            mg_search = st.text_input("작업 검색 (ID·발행일·경로)", value="", placeholder="예: 1988, p01", key="manage_search_input")
        with mg_c2:
            mg_status_filter = st.selectbox("상태 필터", options=["전체", "pending", "completed", "needs_review", "failed", "processing"], key="manage_status_filter")
        mg_page_size = 50
        mg_statuses = None if mg_status_filter == "전체" else [mg_status_filter]
        _, mg_total_cnt = db.query_tasks(statuses=mg_statuses, search=mg_search, limit=1, offset=0)
        mg_total_pages = max(1, (mg_total_cnt + mg_page_size - 1) // mg_page_size)
        if "manage_page_num" in st.session_state:
            st.session_state["manage_page_num"] = max(1, min(int(st.session_state["manage_page_num"]), mg_total_pages))
        with mg_c3:
            mg_page_num = int(
                st.number_input(
                    f"페이지 (총 {mg_total_pages}p / {mg_total_cnt:,}건)",
                    min_value=1,
                    max_value=mg_total_pages,
                    value=1,
                    key="manage_page_num",
                )
            )

        all_manage_tasks, _ = db.query_tasks(
            statuses=mg_statuses,
            search=mg_search,
            limit=mg_page_size,
            offset=(mg_page_num - 1) * mg_page_size,
        )
        if not all_manage_tasks:
            st.info("조건에 해당하는 작업이 없습니다.")
        else:
            task_options = {
                t.task_id: f"[{t.status}] {t.task_id} ({t.issue_date or '날짜미상'}, {t.page_num or '?'}면)"
                for t in all_manage_tasks
            }
            sel_manage_id = st.selectbox(
                "편집할 대상 작업 선택:",
                options=list(task_options.keys()),
                format_func=lambda k: task_options[k],
                key="manage_sel_task_id",
            )
            target_t = next(t for t in all_manage_tasks if t.task_id == sel_manage_id)

            with st.form("form_edit_single_task"):
                m_c1, m_c2 = st.columns(2)
                with m_c1:
                    new_status = st.selectbox(
                        "작업 상태 (Status) 변경",
                        options=["pending", "completed", "needs_review", "failed", "processing"],
                        index=["pending", "completed", "needs_review", "failed", "processing"].index(target_t.status)
                        if target_t.status in ["pending", "completed", "needs_review", "failed", "processing"] else 0,
                        help="작업의 상태를 강제로 원하는 상태로 전환합니다.",
                    )
                    new_issue_date = st.text_input("신문 발행일자 (YYYY-MM-DD)", value=target_t.issue_date or "")
                    new_page_num = st.number_input("지면 번호 (Page No.)", min_value=1, max_value=64, value=target_t.page_num or 1)

                with m_c2:
                    new_notes = st.text_area("검수 메모 / 오류 사유 (Review Notes / Error)", value=target_t.error_message or target_t.review_notes or "")
                    new_out_dir = st.text_input("산출물 디렉토리 경로 (Output Dir)", value=target_t.output_dir or "")

                st.caption(f"원본 파일 경로: `{target_t.file_path}` | 최종 갱신(KST): `{format_to_kst(target_t.updated_at)}`")

                save_edit_btn = st.form_submit_button("💾 변경사항 DB에 즉시 적용하기", type="primary", width='stretch')
                if save_edit_btn:
                    db.set_task_status(
                        task_id=target_t.task_id,
                        status=new_status,
                        issue_date=new_issue_date.strip() if new_issue_date.strip() else None,
                        page_num=int(new_page_num),
                        output_dir=new_out_dir.strip() if new_out_dir.strip() else None,
                        error_message=new_notes.strip() if (new_notes.strip() and new_status == "failed") else None,
                        review_notes=new_notes.strip() if (new_notes.strip() and new_status != "failed") else None,
                        clear_error=(new_status != "failed"),
                    )
                    st.toast(f"작업 '{target_t.task_id}'의 정보가 변경되었습니다.", icon="💾")
                    st.session_state["manage_toast"] = f"작업 '{target_t.task_id}'의 정보가 성공적으로 변경되었습니다."
                    st.rerun()

            st.markdown("---")
            del_c1, del_c2 = st.columns([3, 1])
            with del_c1:
                st.caption(f"이 작업(`{target_t.task_id}`)을 큐 데이터베이스에서 안전하게 제거합니다.")
            with del_c2:
                if st.button("🗑️ 이 작업 DB에서 삭제", key=f"btn_del_single_{target_t.task_id}", width='stretch'):
                    db.remove_tasks([target_t.task_id])
                    st.toast(f"작업 '{target_t.task_id}'가 삭제되었습니다.", icon="🗑️")
                    st.session_state["manage_toast"] = f"작업 '{target_t.task_id}'가 안전하게 삭제되었습니다."
                    st.rerun()

    # 서브탭 2: 배치 상태 일괄 재설정
    with manage_sub2:
        st.markdown("##### 🔄 작업 상태 일괄 재설정 및 복구")
        st.caption("비정상 종료나 오류로 인해 상태가 꼬인 작업들을 원클릭으로 일괄 재조정합니다.")

        r_col1, r_col2 = st.columns(2)

        with r_col1:
            with st.container(border=True):
                st.markdown("**1. 멈춘 작업(processing) 복구**")
                st.caption("프로그램 강제 종료 등으로 인해 '처리 중(processing)' 상태로 멈춘 작업을 '대기(pending)' 상태로 되돌립니다.")
                if st.button("⚡ 처리 중(processing) 멈춤 작업 대기 복구", width='stretch', key="btn_reset_stuck_m"):
                    cnt = db.reset_stuck_processing()
                    st.toast(f"총 {cnt}건의 멈춘 작업이 대기 상태로 복구되었습니다.", icon="⚡")
                    st.session_state["manage_toast"] = f"총 {cnt}건의 멈춘 작업이 대기 상태로 복구되었습니다."
                    st.rerun()

        with r_col2:
            with st.container(border=True):
                st.markdown("**2. 실패 작업(failed) 일괄 재시도 설정**")
                st.caption("API 일시 오류 등으로 실패(failed) 처리된 모든 작업을 대기(pending) 상태로 재등록합니다.")
                if st.button("🔄 실패(failed) 작업 전체 대기 재등록", width='stretch', key="btn_reset_failed_m"):
                    cnt = db.reset_failed_tasks()
                    st.toast(f"총 {cnt}건의 실패 작업이 대기 상태로 재등록되었습니다.", icon="🔄")
                    st.session_state["manage_toast"] = f"총 {cnt}건의 실패 작업이 대기 상태로 재등록되었습니다."
                    st.rerun()

        st.markdown("---")
        st.markdown("##### 🔀 조건별 일괄 상태 변경 (전체 DB 대상 · 개수 제한 없음)")
        with st.form("form_bulk_status_change"):
            b_c1, b_c2 = st.columns(2)
            with b_c1:
                from_status = st.selectbox("변경 전 대상 상태 (From)", options=["failed", "needs_review", "pending", "completed"])
            with b_c2:
                to_status = st.selectbox("변경 후 목표 상태 (To)", options=["pending", "completed", "needs_review", "failed"])

            bulk_submit = st.form_submit_button("일괄 상태 변경 실행", width='stretch')
            if bulk_submit:
                up_cnt = db.bulk_update_status_by_current_status(from_status, to_status)
                if up_cnt == 0:
                    st.info(f"'{from_status}' 상태의 작업이 존재하지 않습니다.")
                else:
                    st.toast(f"총 {up_cnt}건의 작업이 '{from_status}' ➔ '{to_status}'로 일괄 변경되었습니다.", icon="✅")
                    st.session_state["manage_toast"] = f"총 {up_cnt}건의 작업이 '{from_status}' ➔ '{to_status}'로 일괄 변경되었습니다."
                    st.rerun()

    # 서브탭 3: 선택 삭제 및 전체 데이터베이스 초기화
    with manage_sub3:
        st.markdown("##### 🗑️ 큐 및 데이터베이스 초기화 (위험 영역)")
        st.markdown(
            """
            <div class="info-callout" style="border-color:#fca5a5; background-color:#fef2f2;">
                <div style="font-size:18px; color:#ef4444;">⚠️</div>
                <div class="info-callout-text" style="color:#991b1b;">
                    <strong>주의:</strong> 초기화 작업은 되돌릴 수 없습니다. 원본 이미지 파일(`data/input`)은 보존되지만, 
                    데이터베이스의 지면 등록 기록 및 처리 진행 상태가 초기화됩니다.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        d_c1, d_c2 = st.columns(2)

        with d_c1:
            with st.container(border=True):
                st.markdown("**1. 대기 큐(pending)만 비우기**")
                st.caption("아직 처리되지 않은 대기(pending) 지면 등록 기록만 제거합니다.")
                if st.button("🧹 대기(pending) 큐만 초기화", width='stretch', key="btn_purge_pending"):
                    del_cnt = db.purge_all_tasks(status="pending")
                    get_cached_scan(settings.dataset_input_dir, force_refresh=True)
                    st.toast(f"대기 큐 {del_cnt}건이 안전하게 초기화되었습니다.", icon="🧹")
                    st.session_state["manage_toast"] = f"대기 큐 {del_cnt}건이 안전하게 초기화되었습니다."
                    st.rerun()

        with d_c2:
            with st.container(border=True):
                st.markdown("**2. 실패(failed) 작업 기록만 비우기**")
                st.caption("실패했던 작업 기록만 큐에서 깨끗하게 제거합니다.")
                if st.button("🧹 실패(failed) 작업만 삭제", width='stretch', key="btn_purge_failed"):
                    del_cnt = db.purge_all_tasks(status="failed")
                    get_cached_scan(settings.dataset_input_dir, force_refresh=True)
                    st.toast(f"실패 작업 기록 {del_cnt}건이 삭제되었습니다.", icon="🧹")
                    st.session_state["manage_toast"] = f"실패 작업 기록 {del_cnt}건이 삭제되었습니다."
                    st.rerun()

        st.markdown("---")
        st.markdown("##### 🚨 전체 데이터베이스 완전 초기화 (Factory Reset)")
        with st.container(border=True):
            st.markdown(
                "<div style='font-size:0.9rem; color:#b91c1c; font-weight:500; margin-bottom:8px;'>"
                "DB 내의 모든 지면 등록 기록, OCR 진행 내역, 메타데이터를 100% 초기 상태로 삭제합니다."
                "</div>",
                unsafe_allow_html=True,
            )
            reset_confirm = st.checkbox(
                "위험을 이해했으며, 데이터베이스의 모든 작업 레코드를 완전히 초기화합니다.",
                value=False,
                key="chk_confirm_full_reset",
            )
            if st.button("💥 전체 DB 완전 초기화 실행", type="primary", width='stretch', key="btn_full_db_reset"):
                if not reset_confirm:
                    st.warning("⚠️ 초기화를 실행하려면 위의 '위험을 이해했으며...' 확인 체크박스에 먼저 체크해주세요.")
                else:
                    tot_purged = db.purge_all_tasks(status=None)
                    get_cached_scan(settings.dataset_input_dir, force_refresh=True)
                    st.toast(f"데이터베이스가 완전 초기화되었습니다! (총 {tot_purged}건 삭제)", icon="💥")
                    st.session_state["manage_toast"] = f"데이터베이스가 완전 초기화되었습니다! (총 {tot_purged}건의 지면 작업 레코드 삭제됨)"
                    st.rerun()

