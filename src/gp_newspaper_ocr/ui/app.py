from __future__ import annotations

import os
import sys
import re
import json
import asyncio
import zipfile
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
from PIL import Image
import streamlit as st

# src 디렉토리를 sys.path에 추가하여 패키지 임포트 보장
_src_dir = str(Path(__file__).resolve().parent.parent.parent)
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

# 장기 실행 Streamlit 프로세스에서 코드 변경 시 메모리 내 캐시 모듈 자동 갱신 (Pydantic 스키마 제외)
import importlib
for _mod_name in [
    "gp_newspaper_ocr.extractor.image_utils",
    "gp_newspaper_ocr.extractor.preprocessor",
    "gp_newspaper_ocr.extractor.hanja_utils",
    "gp_newspaper_ocr.extractor",
    "gp_newspaper_ocr.importer.pdf_importer",
    "gp_newspaper_ocr.importer",
    "gp_newspaper_ocr.orchestrator.batch_runner",
    "gp_newspaper_ocr.orchestrator",
    "gp_newspaper_ocr.search.search_engine",
    "gp_newspaper_ocr.search",
]:
    if _mod_name in sys.modules:
        try:
            importlib.reload(sys.modules[_mod_name])
        except Exception:
            pass

from gp_newspaper_ocr.models.schemas import PageLayoutResult, Article
from gp_newspaper_ocr.config import settings
from gp_newspaper_ocr.orchestrator.db import CheckpointDatabase, make_task_id
from gp_newspaper_ocr.orchestrator.scanner import (
    scan_and_analyze_directory,
    FolderScanSummary,
    ScannedFileInfo,
    compute_fast_file_hash,
)
from gp_newspaper_ocr.orchestrator.batch_runner import BatchOrchestrator
from gp_newspaper_ocr.orchestrator.continuity import find_and_merge_continued_articles
from gp_newspaper_ocr.orchestrator.auditor import audit_archive_issues
from gp_newspaper_ocr.engine.gemini_client import GeminiVisionEngine
from gp_newspaper_ocr.engine.prompts import SYSTEM_INSTRUCTION, USER_PROMPT_TEMPLATE
from gp_newspaper_ocr.extractor.image_utils import (
    render_layout_overlay,
    save_page_assets,
    create_page_zip,
    format_article_txt,
    format_article_md,
)
from gp_newspaper_ocr.extractor.preprocessor import preprocess_newspaper_page
from gp_newspaper_ocr.extractor.hanja_utils import (
    annotate_page_hanja,
    annotate_article_hanja,
    annotate_hanja_with_hangul,
)
from gp_newspaper_ocr.ui.deep_zoom_viewer import render_deep_zoom_viewer
import base64
from gp_newspaper_ocr.importer.pdf_importer import import_newspaper_document, extract_pdf_to_images
from gp_newspaper_ocr.exporter.cms_exporter import (
    generate_cms_article_payload,
    export_dataset_cms_bundle,
    match_article_images,
)
from gp_newspaper_ocr.exporter.catalog import generate_archive_catalog
from gp_newspaper_ocr.exporter.static_site_generator import generate_static_archive_website
from gp_newspaper_ocr.search.search_engine import ArticleSearchEngine
from gp_newspaper_ocr.engine.verifier import AITextVerifier, OCRCorrectionItem, ArticleVerificationReport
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


# Streamlit 버전 호환 반응형 이미지 렌더링 헬퍼 (deprecated 경고 제거)
def show_image(image: Any, caption: Optional[str] = None) -> None:
    try:
        st.image(image, caption=caption, width="stretch")
    except TypeError:
        st.image(image, caption=caption, width='stretch')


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
def get_db() -> CheckpointDatabase:
    settings.ensure_directories()
    return CheckpointDatabase(settings.checkpoint_db_path)


@st.cache_resource
def get_search_engine() -> ArticleSearchEngine:
    settings.ensure_directories()
    return ArticleSearchEngine(settings.checkpoint_db_path)


db = get_db()
search_engine = get_search_engine()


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


def load_page_image_safe(file_path: Union[str, Path], page_num: Optional[int] = None) -> Image.Image:
    """PDF 또는 이미지 지면 파일을 안전하게 PIL Image로 로드합니다 (스캔본 PDF 시 무손실 원본 비트맵 우선 추출)."""
    p = Path(file_path)
    if not p.exists():
        return Image.new("RGB", (1200, 1600), (255, 255, 255))
    if p.suffix.lower() == ".pdf":
        from gp_newspaper_ocr.importer.pdf_importer import probe_pdf_page
        target_idx = (page_num - 1) if (page_num and page_num >= 1) else 0
        _, img = probe_pdf_page(p, page_idx=target_idx, scale=3.0)
        return img
    with Image.open(p) as img:
        return img.convert("RGB")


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
        '<div style="text-align:center; margin-top:6px; margin-bottom:16px;">'
        '<div style="font-size:0.95rem; color:#18181b; font-weight:700; letter-spacing:-0.02em;">국립경국대학교 신문사</div>'
        '<div style="font-size:0.75rem; color:#71717a; font-weight:500; margin-top:2px;">AI 디지털 아카이브 스튜디오</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")
    curr_model = st.session_state.get("custom_model", settings.default_model)
    curr_verifier_model = st.session_state.get("custom_verifier_model", settings.verifier_model)
    if "custom_workers" not in st.session_state:
        st.session_state["custom_workers"] = settings.max_concurrent_workers
    else:
        settings.max_concurrent_workers = st.session_state["custom_workers"]
    curr_workers = st.session_state["custom_workers"]
    has_key = bool(settings.gemini_api_key)

    st.markdown("**🤖 AI 모델 이원화(Tiered) 엔진**")
    st.markdown(f"- 📰 **OCR 비전**: `{curr_model}`")
    st.markdown(f"- 🛡️ **가드레일**: `{curr_verifier_model}`")
    st.markdown(f"- ⚡ **병렬 워커**: `{curr_workers}개 스레드`")
    if curr_model.startswith("mock") or curr_verifier_model.startswith("mock"):
        st.markdown('<span class="shadcn-badge badge-secondary">🧪 모의 시뮬레이션 모드</span>', unsafe_allow_html=True)
    elif has_key:
        st.markdown('<span class="shadcn-badge badge-success">🟢 Gemini API 정상 연결</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="shadcn-badge badge-warning">⚠️ API 키 미설정 (Mock 구동)</span>', unsafe_allow_html=True)

    st.markdown("---")
    stats = db.get_stats()
    st.markdown("**📊 배치 큐 간이 현황**")
    sb_c1, sb_c2, sb_c3 = st.columns(3)
    sb_c1.metric("총 지면", f"{stats['total']}장")
    sb_c2.metric("완료", f"{stats['completed']}장")
    sb_c3.metric("검수대기", f"{stats.get('needs_review', 0)}장")

    st.markdown(
        f'<div style="margin-top:6px;">'
        f'<span class="shadcn-badge badge-success">완료: {stats["completed"]}</span> '
        f'<span class="shadcn-badge badge-warning">대기: {stats["pending"]}</span> '
        f'<span class="shadcn-badge badge-danger">실패: {stats["failed"]}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # API 토큰 사용량 통계 카드
    usage_sum = db.get_usage_summary()
    tot_tokens = usage_sum.get("total_tokens", 0)
    if tot_tokens > 0:
        st.markdown("---")
        st.markdown("**🪙 API 토큰 사용 현황**")
        st.metric("누적 토큰", f"{tot_tokens:,} tokens")
        st.caption(f"프롬프트: {usage_sum.get('prompt_tokens', 0):,} / 생성: {usage_sum.get('output_tokens', 0):,}")
        if usage_sum.get("pages"):
            st.caption(f"지면당 평균: **{usage_sum.get('avg_total_tokens_per_page', 0):.0f}** 토큰/지면")

    st.markdown("---")
    st.markdown("**📋 빠른 데이터 내보내기**")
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
                value=settings.gemini_api_key,
                type="password",
                help="Google AI Studio에서 발급받은 API 키를 입력하세요.",
            )
            model_options = [
                "gemini-3.8-flash",
                "gemini-2.5-flash",
                "gemini-2.0-flash",
                "gemini-2.0-pro-exp-02-05",
                "mock-simulation",
            ]
            ocr_idx = model_options.index(curr_model) if curr_model in model_options else 0
            model_choice = st.selectbox(
                "1. OCR/VLM 메인 모델 (고성능 레이아웃 파싱)",
                options=model_options,
                index=ocr_idx,
            )

            verifier_options = [
                "gemini-3.5-flash-lite",
                "gemini-2.5-flash-lite",
                "gemini-2.0-flash-lite",
                "gemini-3.8-flash",
                "mock-simulation",
            ]
            ver_idx = verifier_options.index(curr_verifier_model) if curr_verifier_model in verifier_options else 0
            verifier_choice = st.selectbox(
                "2. 교열/가드레일 경량 모델 (초고속·저비용 텍스트 검증)",
                options=verifier_options,
                index=ver_idx,
            )

            workers = st.slider(
                "배치 동시 작업자 수",
                min_value=1,
                max_value=10,
                value=st.session_state.get("custom_workers", settings.max_concurrent_workers),
            )
            pad_ratio = st.slider("바운딩 박스 안전 여백 %", min_value=0.0, max_value=0.05, value=settings.padding_ratio, step=0.005)
            retries = st.number_input("최대 재시도 횟수", min_value=1, max_value=5, value=settings.max_retries)

            submitted = st.form_submit_button("설정 저장 및 적용", width='stretch')
            if submitted:
                settings.gemini_api_key = gemini_key
                settings.default_model = model_choice
                settings.verifier_model = verifier_choice
                settings.max_concurrent_workers = workers
                settings.padding_ratio = pad_ratio
                settings.max_retries = int(retries)
                st.session_state["custom_model"] = model_choice
                st.session_state["custom_verifier_model"] = verifier_choice
                st.session_state["custom_workers"] = workers

                env_file = Path(".env")
                env_content = (
                    f"GEMINI_API_KEY={gemini_key}\n"
                    f"DEFAULT_MODEL={model_choice}\n"
                    f"VERIFIER_MODEL={verifier_choice}\n"
                    f"DATASET_INPUT_DIR={settings.dataset_input_dir}\n"
                    f"DATASET_OUTPUT_DIR={settings.dataset_output_dir}\n"
                    f"CHECKPOINT_DB_PATH={settings.checkpoint_db_path}\n"
                    f"MAX_CONCURRENT_WORKERS={workers}\n"
                    f"PADDING_RATIO={pad_ratio}\n"
                    f"MAX_RETRIES={retries}\n"
                )
                with open(env_file, "w", encoding="utf-8") as f:
                    f.write(env_content)
                st.success("설정이 저장되었습니다!")
                st.rerun()


# -----------------------------------------------------------------------------
# 4. 상단 브랜딩 히어로 헤더 & 직관적 AI 운영 현황 대시보드 (KPI Hub)
# -----------------------------------------------------------------------------
emblem_path = Path("logo/언론사로고.jpg")
if not emblem_path.exists():
    emblem_path = Path("logo/신문사_필봉.jpg")

emblem_html = ""
if emblem_path.exists():
    try:
        with open(emblem_path, "rb") as ef:
            b64_str = base64.b64encode(ef.read()).decode("utf-8")
            emblem_html = f'<img src="data:image/jpeg;base64,{b64_str}" class="logo-emblem-img" alt="국립경국대학교 신문사 로고" />'
    except Exception:
        pass

st.markdown(
    f"""
    <div class="shadcn-hero">
        <div class="logo-brand-header">
            {emblem_html}
            <div>
                <h1 class="shadcn-hero-title">
                    <span>🏛️ 국립경국대학교 신문사 AI 디지털 아카이브 스튜디오</span>
                </h1>
                <div class="shadcn-hero-desc">
                    Gemini 3.8 Flash 비전 기반 지면 구조화 · AI 오독 자동 교열 · 한자-한글 독음 병기 · 10배 인터랙티브 정밀 검수
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# AI 실시간 운영 현황 허브 (4대 핵심 지표)
stats = db.get_stats()
tot_pages = stats["total"]
comp_pages = stats["completed"]
needs_rev_pages = stats.get("needs_review", 0)
comp_pct = (comp_pages / tot_pages * 100) if tot_pages > 0 else 0.0

usage_data = db.get_usage_summary()
tot_tokens_cnt = usage_data.get("total_tokens", 0)
avg_tokens_cnt = usage_data.get("avg_total_tokens_per_page", 0)

is_mock_active = curr_model.startswith("mock") or curr_verifier_model.startswith("mock") or not bool(settings.gemini_api_key)
mode_badge = (
    '<span class="shadcn-badge badge-secondary">🧪 Mock 시뮬레이션</span>'
    if is_mock_active
    else f'<span class="shadcn-badge badge-blue">OCR: {curr_model}</span> <span class="shadcn-badge badge-sky">가드레일: {curr_verifier_model}</span>'
)

st.markdown(
    f"""
    <div class="ai-hub-container">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
            <div style="display:flex; align-items:center; gap:8px;">
                <span class="ai-status-pulse"></span>
                <span style="font-weight:700; font-size:1.02rem; color:#18181b;">AI 이원화(Tiered) 엔진 가동 현황</span>
                {mode_badge}
                <span class="shadcn-badge badge-outline">🛡️ 숫자·통계 가드레일 활성</span>
            </div>
            <div style="font-size:0.8rem; color:#71717a;">
                비동기 병렬 워커: <b>{curr_workers}개</b> &nbsp;|&nbsp; 지면 수평/비침 보정: <b>On</b>
            </div>
        </div>
        <div class="ai-kpi-grid">
            <div class="ai-kpi-card">
                <div class="ai-kpi-label">총 아카이브 지면</div>
                <div class="ai-kpi-value">{tot_pages:,} <span style="font-size:0.85rem; font-weight:500; color:#71717a;">장</span></div>
                <div class="ai-kpi-sub">수집 및 등록된 전체 지면</div>
            </div>
            <div class="ai-kpi-card">
                <div class="ai-kpi-label">AI 처리 완료율</div>
                <div class="ai-kpi-value" style="color:#059669;">{comp_pct:.1f}%</div>
                <div class="ai-kpi-sub">{comp_pages:,} / {tot_pages:,} 장 구조화 완료</div>
            </div>
            <div class="ai-kpi-card">
                <div class="ai-kpi-label">AI 검수 대기 (Review)</div>
                <div class="ai-kpi-value" style="color:{'#d97706' if needs_rev_pages > 0 else '#71717a'};">{needs_rev_pages:,} <span style="font-size:0.85rem; font-weight:500;">장</span></div>
                <div class="ai-kpi-sub">활자 오독·가드레일 확인 건</div>
            </div>
            <div class="ai-kpi-card">
                <div class="ai-kpi-label">누적 API 토큰 소비</div>
                <div class="ai-kpi-value" style="color:#0284c7;">{tot_tokens_cnt:,}</div>
                <div class="ai-kpi-sub">지면당 평균 {avg_tokens_cnt:.0f} 토큰</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 무인 자동화 상태 배너 (Info Callout Box - DESIGN.md Section 4.4)
st.markdown(
    """
    <div class="info-callout">
        <div style="font-size:18px; line-height:1; color:#0284c7;">⚡</div>
        <div class="info-callout-text">
            <strong style="color:#0369a1;">무인 자동화 파이프라인 상시 가동 중:</strong>
            <span class="shadcn-badge badge-success">✓ 중복 지면 자동 필터링</span>
            <span class="shadcn-badge badge-success">✓ 지면 간 연계 기사 자동 병합</span>
            <span class="shadcn-badge badge-success">✓ AI 오독·오탈자 자동 교열</span>
            <span class="shadcn-badge badge-sky">🈳 한자 독음 자동 병기</span>
            <div style="font-size:0.78rem; color:#0284c7; margin-top:3px;">
                새로운 신문 문서가 등록되면 중복 정리부터 수평 보정, AI 레이아웃 파싱 및 교열까지 전 과정이 자동으로 수행돼요.
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# 5. 직관적인 5대 워크플로우 탭 구성 (수집 ➔ 실행 ➔ 검수 ➔ 배포 ➔ 관리)
# -----------------------------------------------------------------------------
tab_ingest, tab_batch, tab_qa, tab_dist, tab_manage = st.tabs([
    "📥 지면 수집 · 자동 감지",
    "⚡ AI 배치 분석 · 모니터",
    "🔎 AI 교열 · 10배 정밀 검수",
    "🌐 전문 검색 · CMS 배포",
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
                    target_model = "mock" if use_mock_flag else curr_model
                    target_verifier_model = "mock" if use_mock_flag else curr_verifier_model
                    engine = GeminiVisionEngine(
                        api_key="MOCK" if use_mock_flag else settings.gemini_api_key,
                        model_name=target_model,
                        mock_mode=use_mock_flag,
                    )
                    verifier = AITextVerifier(
                        api_key="MOCK" if use_mock_flag else settings.gemini_api_key,
                        model_name=target_verifier_model,
                        mock_mode=use_mock_flag,
                    )

                    all_image_paths: List[Path] = []
                    temp_extract_dir = settings.dataset_input_dir / "uploaded_temp"
                    temp_extract_dir.mkdir(parents=True, exist_ok=True)

                    with st.spinner("문서 변환 및 지면 분할 중..."):
                        for ufile in uploaded_files:
                            dest_path = temp_extract_dir / ufile.name
                            with open(dest_path, "wb") as f:
                                f.write(ufile.getbuffer())
                            extracted = import_newspaper_document(dest_path, settings.dataset_input_dir)
                            all_image_paths.extend(extracted)

                    st.info(f"총 {len(all_image_paths)}개 지면 이미지가 준비되었습니다. AI 분석을 시작합니다.")

                    p_bar = st.progress(0.0)
                    s_text = st.empty()
                    results_table = []

                    for idx, img_p in enumerate(all_image_paths):
                        s_text.text(f"[{idx+1}/{len(all_image_paths)}] '{img_p.name}' 지면 분석 중...")
                        try:
                            raw_img = Image.open(img_p)
                            proc_img = preprocess_newspaper_page(raw_img) if use_preproc else raw_img
                            res = engine.analyze_page(proc_img)
                            raw_res = res.model_copy(deep=True)
                            v_sum = None

                            if up_ai_verify and not use_mock_flag:
                                s_text.text(f"[{idx+1}/{len(all_image_paths)}] '{img_p.name}' AI 오독 자동 교열 중...")
                                res, v_sum = verifier.verify_page_articles(res)

                            # 한자-한글 독음 자동 병기 (예: 總學生會 -> 總學生會(총학생회))
                            res = annotate_page_hanja(res)

                            date_str = (res.issue_date or "unknown_date").replace(".", "-").replace("/", "-")
                            p_str = f"p{res.page_num:02d}" if res.page_num else "p01"
                            out_dir = settings.dataset_output_dir / f"{date_str}_{p_str}"

                            save_info = save_page_assets(
                                image=proc_img,
                                page_result=res,
                                output_dir=out_dir,
                                padding_ratio=settings.padding_ratio,
                                raw_page_result=raw_res if up_ai_verify else None,
                                verification_summary=v_sum,
                            )

                            search_engine.index_page_articles(res, out_dir)
                            db.register_files([img_p], auto_dedup=True)
                            db_tid = make_task_id(img_p)
                            needs_rev = (v_sum is not None and any(r.needs_reinspection for r in v_sum.articles_reports))
                            db.set_task_status(
                                task_id=db_tid,
                                status="needs_review" if needs_rev else "completed",
                                issue_date=res.issue_date,
                                page_num=res.page_num,
                                output_dir=str(out_dir),
                                review_notes="AI 검수 확인 필요 (숫자 또는 원문 손상 감지)" if needs_rev else None,
                            )

                            results_table.append({
                                "파일명": img_p.name,
                                "발행일": res.issue_date or "-",
                                "면수": f"{res.page_num}면" if res.page_num else "-",
                                "기사 수": len(res.articles),
                                "시각 자산 수": len(res.visual_assets),
                                "저장 폴더": out_dir.name,
                            })
                        except Exception as e:
                            st.error(f"'{img_p.name}' 처리 실패: {e}")

                        p_bar.progress((idx + 1) / len(all_image_paths))

                    # 분석 직후 자동 연계 기사 병합
                    auto_merged = find_and_merge_continued_articles(settings.dataset_output_dir)

                    s_text.text("모든 지면 분석 완료!")
                    get_cached_scan(settings.dataset_input_dir, force_refresh=True)
                    st.success(f"총 {len(results_table)}개 지면 처리 완료! (지면 간 연계 기사 {len(auto_merged)}건 자동 병합됨)")
                    st.dataframe(results_table, width='stretch')

            with up_btn2:
                if st.button("📥 data/input 폴더에 저장 및 배치 큐 등록", width='stretch', key="btn_queue_direct"):
                    registered_count = 0
                    for ufile in uploaded_files:
                        dest = settings.dataset_input_dir / ufile.name
                        with open(dest, "wb") as f:
                            f.write(ufile.getbuffer())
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
            found_files = sorted([p for p in scan_folder_p.rglob("*") if p.suffix.lower() in valid_exts and p.is_file()])
            st.caption(f"폴더 내 발견된 문서 파일: **{len(found_files)}개**")

            f_btn1, f_btn2 = st.columns(2)
            with f_btn1:
                if st.button("📥 이 폴더의 모든 지면을 배치 큐(DB)에 일괄 등록", width='stretch', key="btn_queue_folder"):
                    cnt = db.register_files(found_files, auto_dedup=True)
                    get_cached_scan(settings.dataset_input_dir, force_refresh=True)
                    st.success(f"성공! 총 {cnt}건의 파일이 배치 대기 큐에 등록되었습니다 (중복 자동 정리 완료).")
            with f_btn2:
                if st.button("🧹 중복 대기 작업 정리 (Deduplicate)", width='stretch', key="btn_dedup_folder"):
                    dedup_res = db.deduplicate_tasks()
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

    stats = db.get_stats()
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
        st.markdown(f'<div class="shadcn-card"><div class="shadcn-card-title">전체 등록 지면</div><div class="shadcn-card-value">{tot:,}</div></div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="shadcn-card"><div class="shadcn-card-title">처리 완료 (Completed)</div><div class="shadcn-card-value" style="color:#16a34a;">{comp:,}</div></div>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="shadcn-card"><div class="shadcn-card-title">처리 대기 (Pending)</div><div class="shadcn-card-value" style="color:#ca8a04;">{pend:,}</div></div>', unsafe_allow_html=True)
    with m4:
        st.markdown(f'<div class="shadcn-card"><div class="shadcn-card-title">실패 / 재검수</div><div class="shadcn-card-value" style="color:#dc2626;">{fail + needs_rev:,}</div></div>', unsafe_allow_html=True)

    st.progress(prog_pct, text=f"전체 아카이빙 완료 진행률: {prog_pct * 100:.1f}% ({comp}/{tot} 지면)")

    st.markdown("---")
    st.markdown("##### 🚀 배치 작업 실행 및 제어")

    b_act1, b_act_w, b_act2, b_act3, b_act4 = st.columns([1, 1.2, 1.8, 1, 1])

    with b_act1:
        batch_n = st.selectbox("배치 처리 수량", options=[5, 10, 25, 50, 100, 200], index=0)

    with b_act_w:
        init_workers = st.session_state.get("custom_workers", settings.max_concurrent_workers)
        active_workers = st.slider(
            "⚡ 동시 워커 수",
            min_value=1,
            max_value=10,
            value=init_workers,
            key="tab2_workers_slider",
            help="비동기로 병렬 처리할 작업자(스레드) 수입니다. API 동시 호출 및 이미지 크롭/OCR 속도를 제어합니다.",
        )
        if active_workers != st.session_state.get("custom_workers"):
            st.session_state["custom_workers"] = active_workers
            settings.max_concurrent_workers = active_workers

    # 실시간 진행 상황 및 로그 표시용 컨테이너
    progress_placeholder = st.empty()
    status_text_placeholder = st.empty()
    console_placeholder = st.empty()

    with b_act2:
        btn_label = f"▶️ AI 배치 시작하기 ({batch_n}건 / 워커 {active_workers}개)"
        if st.button(btn_label, type="primary", width='stretch', key="btn_run_batch_main"):
            is_mock = not bool(settings.gemini_api_key)
            engine = GeminiVisionEngine(
                api_key="MOCK" if is_mock else settings.gemini_api_key,
                model_name="mock" if is_mock else settings.default_model,
                mock_mode=is_mock,
            )

            # 실시간 로그 버퍼 및 콜백 정의
            log_messages: List[str] = []

            def _on_log(msg: str):
                kst_now = datetime.datetime.now(KST).strftime("%H:%M:%S")
                log_messages.append(f"[{kst_now}] {msg}")
                # 최근 12개 로그 표시
                recent_logs = log_messages[-12:]
                lines_html = "".join(
                    f'<div class="live-console-line"><span class="live-console-ts">{l[:10]}</span><span class="live-console-msg">{l[10:]}</span></div>'
                    for l in recent_logs
                )
                console_placeholder.markdown(
                    f'<div class="live-console-box">{lines_html}</div>',
                    unsafe_allow_html=True,
                )

            def _on_progress(done: int, total: int, step_desc: str):
                pct = done / total if total > 0 else 0.0
                progress_placeholder.progress(
                    pct,
                    text=f"⚡ 실시간 작업 진행률: {done}/{total} 지면 ({pct*100:.1f}%)"
                )
                status_text_placeholder.info(f"🔄 **실시간 작업 진행 중:** {step_desc}")

            orchestrator = BatchOrchestrator(
                db=db,
                engine=engine,
                max_workers=active_workers,
                enable_ai_verification=True,
                log_callback=_on_log,
                progress_callback=_on_progress,
            )

            _on_log(f"⚡ 병렬 워커 {active_workers}개로 {batch_n}개 지면 처리 루프를 가동합니다.")
            batch_res = asyncio.run(orchestrator.run_batch(limit=batch_n, auto_dedup=True, auto_merge_continuity=True))

            progress_placeholder.progress(1.0, text=f"✅ 배치 완료: 총 {batch_res.get('total', 0)}건 중 {batch_res.get('success', 0)}건 성공")
            status_text_placeholder.empty()
            st.toast(
                f"🎉 배치 처리 완료! (성공: {batch_res.get('success', 0)}/{batch_res.get('total', 0)}건)",
                icon="✅",
            )
            st.session_state["batch_toast"] = (
                f"배치 처리가 모두 완료되었어요! (성공: {batch_res.get('success', 0)}/{batch_res.get('total', 0)}건, "
                f"연계 기사 {batch_res.get('merged_stories', 0)}건 자동 병합됨)"
            )
            st.rerun()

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

    all_t = db.get_all_tasks(limit=500)
    done_t = [t for t in all_t if t.status in {"completed", "needs_review"} and t.output_dir]

    f_c1, f_c2 = st.columns([2, 1])
    with f_c1:
        qa_filter = st.radio("검수 대상 필터:", ["⚠️ AI 교열 재검수 필요 (needs_review)만", "전체 완료 지면"], horizontal=True)
    with f_c2:
        needs_cnt = len([t for t in all_t if t.status == "needs_review"])
        st.markdown(f'<div style="padding-top:8px;"><span class="shadcn-badge badge-warning">검수 대기: {needs_cnt}장</span></div>', unsafe_allow_html=True)

    if qa_filter.startswith("⚠️"):
        done_t = [t for t in done_t if t.status == "needs_review"]

    if not done_t:
        st.info("선택한 필터 조건에 해당하는 지면이 없습니다.")
    else:
        select_map = {}
        for t in done_t:
            prefix = "⚠️ [재점검] " if t.status == "needs_review" else "🟢 "
            date_p = t.issue_date or "날짜 미상"
            page_p = f"{t.page_num}면" if t.page_num else "지면"
            select_map[t.task_id] = f"{prefix} {date_p} ({page_p}) · {t.task_id}"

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
        overlay_p = out_dir / "debug_overlay.jpg"

        top_l, top_r = st.columns([3, 1])
        with top_l:
            st.markdown(f"**산출물 경로:** `{out_dir}`")
        with top_r:
            zip_p = create_page_zip(out_dir)
            with open(zip_p, "rb") as zf:
                st.download_button(
                    label="📦 전체 산출물 ZIP 다운로드",
                    data=zf.read(),
                    file_name=f"{out_dir.name}_archive.zip",
                    mime="application/zip",
                    width='stretch',
                )

        st.markdown("---")
        q_l, q_r = st.columns([1, 1])

        meta_d = {}
        if meta_p.exists():
            with open(meta_p, "r", encoding="utf-8") as f:
                meta_d = json.load(f)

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
        with q_l:
            st.markdown("##### 🔬 10배 인터랙티브 딥 줌 (Deep Zoom) 원본·오버레이 검수")
            v_tab1, v_tab2 = st.tabs(["🔍 인터랙티브 딥 줌 (10x Pan & Zoom)", "🖼️ 표준 정적 뷰어"])
            with v_tab1:
                render_deep_zoom_viewer(
                    original_image=curr_t.file_path,
                    overlay_image=overlay_p if overlay_p.exists() else None,
                    height=630,
                    focus_box=target_focus_box,
                )
            with v_tab2:
                mode = st.radio("표시 모드:", ["레이아웃 오버레이 (Overlay)", "스캔 원본 (Original)"], horizontal=True, key=f"std_mode_{chosen_id}")
                if mode.startswith("레이아웃") and overlay_p.exists():
                    show_image(Image.open(overlay_p), caption="AI 레이아웃 검출 (파랑:기사, 초록:사진, 보라:누끼, 주황:광고)")
                elif Path(curr_t.file_path).exists():
                    show_image(Image.open(curr_t.file_path), caption="스캔 원본 지면")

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

                st.markdown(
                    f"""
                    <div style="margin-bottom:12px;">
                        <span class="article-meta-chip">🏷️ 제호: {meta_d.get('masthead', '국립경국대신문')}</span>
                        <span class="article-meta-chip">📅 발행일: {meta_d.get('issue_date', '미상')}</span>
                        <span class="article-meta-chip">📰 호수: {meta_d.get('issue_number', '미상')}</span>
                        <span class="article-meta-chip">📄 면수: {meta_d.get('page_num', '1')}면</span>
                        <span class="article-meta-chip">📂 분류: {target_art_d.get('category', '일반')}</span>
                        <span class="article-meta-chip">✍️ 기자: {target_art_d.get('byline', '미상')}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                new_hl = st.text_input("기사 표제(Headline)", value=target_art_d.get("headline", ""))
                new_sub = st.text_input("기사 부제(Subtitle)", value=target_art_d.get("subtitle", "") or "")
                new_byl = st.text_input("담당 기자(Byline)", value=target_art_d.get("byline", "") or "")
                new_body = st.text_area("기사 본문 텍스트", value=target_art_d.get("body_text", ""), height=240)

                c_sv, c_tx, c_md = st.columns(3)
                with c_sv:
                    if st.button("💾 수정사항 저장하기", type="primary", width='stretch'):
                        target_art_d["headline"] = annotate_hanja_with_hangul(new_hl)
                        target_art_d["subtitle"] = annotate_hanja_with_hangul(new_sub)
                        target_art_d["byline"] = new_byl
                        target_art_d["body_text"] = annotate_hanja_with_hangul(new_body)
                        meta_d["articles"][sel_art_idx] = target_art_d

                        with open(meta_p, "w", encoding="utf-8") as f:
                            json.dump(meta_d, f, ensure_ascii=False, indent=2)

                        up_page = PageLayoutResult.model_validate(meta_d)
                        save_page_assets(load_page_image_safe(curr_t.file_path, curr_t.page_num), up_page, out_dir)
                        search_engine.index_page_articles(up_page, out_dir)
                        st.success("수정 사항(한자 독음 자동 병기 포함)이 검색 색인에 안전하게 저장되었어요!")

                with c_tx:
                    up_page = PageLayoutResult.model_validate(meta_d)
                    up_art = Article.model_validate(target_art_d)
                    st.download_button(
                        label="📄 TXT 받기",
                        data=format_article_txt(up_art, up_page),
                        file_name=f"{target_art_d.get('id')}_{new_hl[:15]}.txt",
                        width='stretch',
                    )

                with c_md:
                    st.download_button(
                        label="📑 MD 받기",
                        data=format_article_md(up_art, up_page),
                        file_name=f"{target_art_d.get('id')}_{new_hl[:15]}.md",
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
                                    api_key=settings.gemini_api_key,
                                    model_name=curr_verifier_model,
                                )
                                target_art_obj = Article.model_validate(target_art_d)
                                ctx = f"{meta_d.get('masthead', '')} {meta_d.get('issue_date', '')} {meta_d.get('page_num', '')}면"
                                v_rep = v_engine.verify_article(target_art_obj, page_context=ctx)
                                st.session_state[f"qa_verify_rep_{chosen_id}_{target_art_d.get('id')}"] = v_rep
                                st.rerun()
                            except Exception as ve:
                                st.error(f"검증에 실패했어요: {ve}")

                with v_col2:
                    if st.button("⚡ 지면 전체 AI 교열 & 저장하기", width='stretch', key="btn_qa_verify_all"):
                        with st.spinner(f"{curr_verifier_model}로 지면의 모든 기사에 대해 AI 교열을 수행 중이에요..."):
                            try:
                                v_engine = AITextVerifier(
                                    api_key=settings.gemini_api_key,
                                    model_name=curr_verifier_model,
                                )
                                page_obj = PageLayoutResult.model_validate(meta_d)
                                up_page_obj, v_summary = v_engine.verify_page_articles(page_obj)
                                up_page_obj = annotate_page_hanja(up_page_obj)

                                with open(meta_p, "w", encoding="utf-8") as f:
                                    f.write(up_page_obj.model_dump_json(indent=2))
                                save_page_assets(load_page_image_safe(curr_t.file_path, curr_t.page_num), up_page_obj, out_dir)
                                search_engine.index_page_articles(up_page_obj, out_dir)
                                st.success(f"일괄 교열이 완료되었어요! 총 {v_summary.total_articles}개 기사 중 {v_summary.corrected_articles_count}개 기사에서 {v_summary.total_corrections}건이 수정되었어요.")
                                st.rerun()
                            except Exception as ve:
                                st.error(f"일괄 검증에 실패했어요: {ve}")

                with v_col3:
                    if st.button("🈳 지면 한자 독음 일괄 병기하기", width='stretch', key=f"btn_qa_hanja_{chosen_id}"):
                        try:
                            page_obj = PageLayoutResult.model_validate(meta_d)
                            annotated_page = annotate_page_hanja(page_obj)
                            with open(meta_p, "w", encoding="utf-8") as f:
                                f.write(annotated_page.model_dump_json(indent=2))
                            save_page_assets(load_page_image_safe(curr_t.file_path, curr_t.page_num), annotated_page, out_dir)
                            search_engine.index_page_articles(annotated_page, out_dir)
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
                            f'<span class="diff-orig">{c.original_snippet}</span> '
                            f'<span class="diff-arrow">➔</span> '
                            f'<span class="diff-corr">{c.corrected_snippet}</span> '
                            f'<span class="diff-reason">({c.reason})</span>'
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
                            save_page_assets(Image.open(curr_t.file_path), up_page, out_dir)
                            search_engine.index_page_articles(up_page, out_dir)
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
                    st.markdown("##### 🎨 분리된 시각 자산 및 ✂️ 레이아웃 수동 보정 (Bounding-Box Editor)")
                    v_g_cols = st.columns(min(3, len(v_assets)))
                    for v_i, v_it in enumerate(v_assets):
                        with v_g_cols[v_i % len(v_g_cols)]:
                            v_id = v_it.get("id")
                            is_nukki = (v_it.get("shape_type") == "irregular")
                            png_p = out_dir / "visual_assets" / f"{v_id}_{v_it.get('asset_type')}.png"
                            jpg_p = out_dir / "visual_assets" / f"{v_id}_{v_it.get('asset_type')}.jpg"

                            if not png_p.exists(): png_p = out_dir / f"{v_id}.png"
                            if not jpg_p.exists(): jpg_p = out_dir / f"{v_id}.jpg"

                            real_f = png_p if png_p.exists() else jpg_p
                            if real_f.exists():
                                if is_nukki:
                                    st.markdown('<div class="checkerboard-box">', unsafe_allow_html=True)
                                    show_image(Image.open(real_f), caption=f"✨ [누끼/투명PNG] {v_id}")
                                    st.markdown('</div>', unsafe_allow_html=True)
                                else:
                                    show_image(Image.open(real_f), caption=f"📷 [{v_it.get('asset_type')}] {v_id}")
                                if v_it.get("caption"):
                                    st.caption(f"**캡션:** {v_it.get('caption')}")

                    # ✂️ 시각 자산(사진/삽화) 영역 수동 미세 조정 & 재크롭 에디터
                    with st.expander("✂️ 시각 자산(사진/삽화) 영역 수동 보정 & 즉각 재크롭 (Manual Bounding-Box Re-crop)"):
                        st.markdown(
                            "<div style='font-size:0.83rem; color:#475569; margin-bottom:12px;'>"
                            "사진에 캡션 글자가 포함되었거나 테두리가 어색하게 잘린 경우, 0~1000 정규화 좌표를 미세 조정한 뒤 "
                            "<b>[선택 자산 즉각 재크롭]</b>을 누르면 원본 지면에서 깨끗하게 다시 잘라내어 저장합니다."
                            "</div>",
                            unsafe_allow_html=True,
                        )
                        v_names = [f"[{v.get('id')}] {v.get('asset_type')} (캡션: {str(v.get('caption') or '없음')[:15]})" for v in v_assets]
                        sel_v_idx = st.selectbox("보정할 시각 자산 선택:", range(len(v_assets)), format_func=lambda i: v_names[i], key=f"sel_v_box_{chosen_id}")
                        target_v = v_assets[sel_v_idx]
                        cur_box = target_v.get("box") or {"ymin": 100.0, "xmin": 100.0, "ymax": 300.0, "xmax": 300.0}

                        b_c1, b_c2, b_c3, b_c4 = st.columns(4)
                        new_ymin = b_c1.number_input("상단 ymin (0~1000)", min_value=0.0, max_value=1000.0, value=float(cur_box.get("ymin", 0.0)), step=5.0, key=f"v_ymin_{target_v.get('id')}")
                        new_xmin = b_c2.number_input("좌측 xmin (0~1000)", min_value=0.0, max_value=1000.0, value=float(cur_box.get("xmin", 0.0)), step=5.0, key=f"v_xmin_{target_v.get('id')}")
                        new_ymax = b_c3.number_input("하단 ymax (0~1000)", min_value=0.0, max_value=1000.0, value=float(cur_box.get("ymax", 1000.0)), step=5.0, key=f"v_ymax_{target_v.get('id')}")
                        new_xmax = b_c4.number_input("우측 xmax (0~1000)", min_value=0.0, max_value=1000.0, value=float(cur_box.get("xmax", 1000.0)), step=5.0, key=f"v_xmax_{target_v.get('id')}")

                        if st.button("✂️ 선택 시각 자산 즉각 재크롭 및 저장하기", type="primary", width="stretch", key=f"btn_recrop_{target_v.get('id')}"):
                            try:
                                target_v["box"] = {
                                    "ymin": new_ymin,
                                    "xmin": new_xmin,
                                    "ymax": new_ymax,
                                    "xmax": new_xmax,
                                }
                                meta_d["visual_assets"][sel_v_idx] = target_v
                                with open(meta_p, "w", encoding="utf-8") as f:
                                    json.dump(meta_d, f, ensure_ascii=False, indent=2)

                                up_page = PageLayoutResult.model_validate(meta_d)
                                page_img = load_page_image_safe(curr_t.file_path, curr_t.page_num)
                                save_page_assets(page_img, up_page, out_dir, padding_ratio=0.0)
                                # 오버레이 다시 렌더링
                                overlay_img = render_layout_overlay(page_img, up_page)
                                overlay_img.save(overlay_p, format="JPEG", quality=90)
                                st.success(f"시각 자산 '{target_v.get('id')}'의 좌표가 업데이트되고 텍스트 침범 없이 깨끗하게 재크롭되었습니다!")
                                st.rerun()
                            except Exception as re_err:
                                st.error(f"재크롭 실패: {re_err}")


# =============================================================================
# TAB 4: 아카이브 탐색 & CMS 배포 (Search & Distribution)
# =============================================================================
with tab_dist:
    st.markdown("#### 🏛️ 아카이브 전문 검색 & CMS 기사 배포 스튜디오")
    st.markdown(
        '<div class="workflow-nav-desc">'
        'FTS5 초고속 전문 검색으로 과거 기사를 찾고, '
        '기사와 1:1 매칭된 사진과 함께 웹 뉴스 CMS로 즉시 발행하거나 벌크 패키징합니다.'
        '</div>',
        unsafe_allow_html=True,
    )

    dist_sub1, dist_sub2, dist_sub3, dist_sub4, dist_sub5 = st.tabs([
        "🔎 기사 전문 검색",
        "🌐 CMS 웹 기사 배포",
        "🚀 정적 웹 아카이브 사이트 빌드",
        "📋 호수 완결성 감사",
        "🔗 지면 간 연계 기사",
    ])

    # 서브탭 1: 전문 검색
    with dist_sub1:
        st.markdown("##### 🔎 신문 기사 전문(Full-Text) 검색 엔진")
        st.caption("SQLite FTS5 가상 테이블을 활용하여 수만 건의 기사 본문, 표제, 기자명을 0.05초 내로 검색합니다.")

        s_col1, s_col2, s_col3 = st.columns([3, 1, 1])
        with s_col1:
            search_q = st.text_input("검색어 입력 (예: 총학생회, 심포지엄, 축제, 학술, 박 교수)", placeholder="검색할 키워드를 입력하세요...")
        with s_col2:
            search_cat = st.selectbox("기사 분류", ["전체", "학술/보도", "문화/기획", "사설", "보도"], index=0)
        with s_col3:
            search_yr = st.selectbox("발행 연도", ["전체", "1994", "1988", "1985", "1980"], index=0)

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
                # 기본 선택 기사 설정 (첫 번째 검색 결과)
                current_art_id = st.session_state.get("selected_search_art_id")
                current_art_dir = st.session_state.get("selected_search_art_dir")

                matching_current = any(
                    r["article_id"] == current_art_id and r.get("output_dir") == current_art_dir
                    for r in results
                )
                if not matching_current and results:
                    st.session_state["selected_search_art_id"] = results[0]["article_id"]
                    st.session_state["selected_search_art_dir"] = results[0].get("output_dir")
                    current_art_id = results[0]["article_id"]
                    current_art_dir = results[0].get("output_dir")

                # 2열 반응형 레이아웃: 좌측 검색 목록 / 우측 기사 상세 뷰어
                res_col_list, res_col_detail = st.columns([5, 6], gap="large")

                # 1. 좌측: 검색 결과 목록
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
                                <div class="search-result-title">{r['headline']}</div>
                                <div class="search-result-meta">
                                    <span class="shadcn-badge badge-outline">{r['masthead']} {r['issue_number']}</span>
                                    <span class="shadcn-badge badge-secondary">{r['issue_date']} ({r['page_num']}면)</span>
                                    <span class="shadcn-badge badge-sky">{r['category']}</span>
                                    <span>✍️ {r['byline'] or '기자 미상'}</span>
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

                # 2. 우측: 클릭된 기사 상세 뷰어
                with res_col_detail:
                    sel_id = st.session_state.get("selected_search_art_id")
                    sel_dir = st.session_state.get("selected_search_art_dir")

                    if sel_id:
                        detail = search_engine.get_article_details(sel_id, output_dir=sel_dir)
                    else:
                        detail = None

                    if detail:
                        st.markdown("##### 📰 기사 전문 및 원본 뷰어")
                        st.markdown(
                            f"""
                            <div class="article-detail-container">
                                <div class="article-detail-masthead">
                                    <span>📰 <b>{detail.get('masthead', '대학신문')}</b> {detail.get('issue_number', '')}</span>
                                    <span>📅 {detail.get('issue_date', '')} | 📄 {detail.get('page_num', 1)}면 | <span class="shadcn-badge badge-sky">{detail.get('category', '보도')}</span></span>
                                </div>
                                <div class="article-detail-title">{detail.get('headline', '')}</div>
                                {f'<div class="article-detail-subtitle">{detail.get("subtitle")}</div>' if detail.get("subtitle") else ''}
                                <div class="article-detail-meta">
                                    <span>✍️ <b>기자/필자:</b> {detail.get('byline') or '기자 미상'}</span>
                                    <span>📂 <b>지면 폴더:</b> {Path(detail.get('output_dir', '')).name}</span>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        # 첨부 사진 및 시각 자산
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

                        # 기사 본문 전문
                        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
                        st.markdown("###### 📝 기사 본문 전문")
                        body_txt = detail.get("body_text", "")
                        if body_txt:
                            st.markdown(
                                f'<div class="article-detail-body">{body_txt}</div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            st.info("기사 본문 텍스트가 비어 있습니다.")

                        # 액션 툴바: 텍스트 복사 및 지면 검수 탭 이동
                        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)
                        act_c1, act_c2 = st.columns(2)
                        with act_c1:
                            if st.button("🔍 [지면 검수] 탭에서 원본 지면 확인", key=f"btn_jump_qa_{detail.get('article_id')}", width="stretch"):
                                out_p_name = Path(detail.get("output_dir", "")).name
                                if out_p_name:
                                    st.session_state["review_folder_selector"] = out_p_name
                                    st.success(f"'{out_p_name}' 지면이 선택되었습니다. 상단 [🔍 3. 아카이브 검수] 탭에서 전체 지면을 확인하세요.")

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

                        # 지면 전체 레이아웃 (Overlay)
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
        if st.button("🔄 전문 검색 색인(FTS5) 전체 재구축하기"):
            indexed_total = search_engine.index_all_output_pages(settings.dataset_output_dir)
            st.success(f"총 {indexed_total}건의 기사가 전문 검색 색인에 성공적으로 등록되었어요!")

    # 서브탭 2: CMS 배포 & 사진 매칭
    with dist_sub2:
        st.markdown("##### 🌐 뉴스 웹사이트(CMS) 자동 업로드 및 기사-사진 매칭")
        st.caption("기사 본문과 사진의 기하학적 공간 매칭 결과를 검증하고, 실제 웹사이트에 렌더링될 형태로 미리보고 Webhook으로 전송합니다.")

        all_pub_t = db.get_all_tasks(limit=500)
        done_pub_t = [t for t in all_pub_t if t.status in {"completed", "needs_review"} and t.output_dir]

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
                    cms_art_idx = st.selectbox("웹 기사 선택:", range(len(cms_page_res.articles)), format_func=lambda i: cms_art_opts[i])

                target_cms_art = cms_page_res.articles[cms_art_idx]

                featured_asset, gallery_assets = match_article_images(target_cms_art, cms_page_res, cms_out_dir)
                cms_payload = generate_cms_article_payload(target_cms_art, cms_page_res, cms_out_dir)

                st.markdown("---")
                cms_prev_c, cms_ops_c = st.columns([1.6, 1])

                with cms_prev_c:
                    st.markdown("###### 👁️ 웹사이트 실시간 렌더링 미리보기")
                    st.markdown(
                        f"""
                        <div class="cms-article-preview">
                            <div style="margin-bottom:12px;">
                                <span class="shadcn-badge badge-default">{target_cms_art.category or '보도'}</span>
                                <span class="shadcn-badge badge-outline">{cms_page_res.masthead} {cms_page_res.issue_number}</span>
                                <span class="shadcn-badge badge-secondary">{cms_page_res.page_num}면</span>
                            </div>
                            <h1 class="cms-article-headline">{cms_payload.title}</h1>
                            {f'<div class="cms-article-subtitle">{cms_payload.subtitle}</div>' if cms_payload.subtitle else ''}
                            <div class="cms-article-byline">
                                <span><b>작성:</b> {cms_payload.author}</span>
                                <span><b>발행일:</b> {cms_payload.date}</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.markdown(cms_payload.content_html, unsafe_allow_html=True)

                with cms_ops_c:
                    st.markdown("###### 📷 연동 미디어 (CMS Media)")
                    if featured_asset and Path(featured_asset.local_path).exists():
                        show_image(Image.open(featured_asset.local_path), caption=f"[대표 사진] {featured_asset.caption}")
                    for ga in gallery_assets:
                        if Path(ga.local_path).exists():
                            show_image(Image.open(ga.local_path), caption=f"[본문 사진] {ga.caption}")

                    st.markdown("---")
                    st.markdown("###### 🚀 CMS 배포 & 다운로드")
                    st.download_button(
                        label="💾 CMS 업로드 JSON 다운로드",
                        data=cms_payload.model_dump_json(indent=2),
                        file_name=f"{cms_payload.slug}.json",
                        mime="application/json",
                        width='stretch',
                    )

                    if st.button("📦 전체 CMS 벌크 번들 JSON 생성", width='stretch'):
                        bundle_p = export_dataset_cms_bundle(settings.dataset_output_dir)
                        with open(bundle_p, "rb") as bf:
                            st.download_button(
                                label="⬇️ cms_bulk_upload_payload.json 받기",
                                data=bf.read(),
                                file_name="cms_bulk_upload_payload.json",
                                mime="application/json",
                                width='stretch',
                            )

    # 서브탭 3: 정적 웹 아카이브 사이트 빌드
    with dist_sub3:
        st.markdown("##### 🚀 독립형 정적 웹 아카이브 사이트 (Static Web Archive) 원클릭 빌드")
        st.markdown(
            "<div style='font-size:0.88rem; color:#475569; margin-bottom:14px;'>"
            "DB 서버나 백엔드 없이도 학교 홈페이지 서브도메인, GitHub Pages, 대학 도서관 웹서버에 즉시 호스팅 가능한 "
            "<b>모던 반응형 단일 HTML 웹 아카이브 컬렉션</b>을 한 번의 클릭으로 빌드합니다. "
            "실시간 키워드 검색, 기사 모달 뷰어, 첨부 사진 갤러리가 모두 포함됩니다."
            "</div>",
            unsafe_allow_html=True,
        )

        static_out_dir = settings.dataset_output_dir / "static_web_archive"
        s_c1, s_c2 = st.columns([2, 1])
        with s_c1:
            site_name = st.text_input("웹 아카이브 사이트 명칭", value="국립경국대학교 신문사 디지털 아카이브")
        with s_c2:
            st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
            build_btn = st.button("🔨 정적 아카이브 사이트 지금 빌드하기", type="primary", width="stretch", key="btn_build_static_site")

        if build_btn:
            with st.spinner("전체 기사와 고화질 사진을 통합하여 모던 정적 웹사이트를 생성 중..."):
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
                # 사이트 전체를 ZIP으로 압축하여 다운로드
                static_zip = settings.dataset_output_dir / "static_web_archive.zip"
                with zipfile.ZipFile(static_zip, "w", zipfile.ZIP_DEFLATED) as sz:
                    for f_item in static_out_dir.rglob("*"):
                        if f_item.is_file():
                            sz.write(f_item, arcname=str(f_item.relative_to(static_out_dir)))
                with open(static_zip, "rb") as zf:
                    st.download_button(
                        label="📦 웹 호스팅용 전체 정적 웹사이트 ZIP 다운로드",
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
        st.markdown("##### 📋 호수별 지면 완결성 감사 (Audit & Missing Pages Detection)")
        st.caption("전체 산출물 지면을 전수 조사하여 호수별 빠진 면(예: 1~8면 중 5면 누락) 및 날짜/호수 불일치를 실시간 진단합니다.")

        if st.button("🔄 아카이브 호수 완결성 정밀 감사 실행", type="primary", key="btn_run_audit_dist"):
            reports = audit_archive_issues(settings.dataset_output_dir)
            st.session_state["audit_reports"] = reports

        audit_reports = st.session_state.get("audit_reports", audit_archive_issues(settings.dataset_output_dir))

        if not audit_reports:
            st.info("현재 산출물 폴더에 생성된 지면이 없습니다.")
        else:
            total_issues = len(audit_reports)
            complete_issues = len([r for r in audit_reports if r.is_complete])
            incomplete_issues = total_issues - complete_issues

            au_c1, au_c2, au_c3 = st.columns(3)
            au_c1.metric("총 발행 호수", f"{total_issues}개 호수")
            au_c2.metric("완결 호수", f"{complete_issues}개")
            au_c3.metric("누락/경고 호수", f"{incomplete_issues}개")

            st.markdown("---")
            for r in audit_reports:
                icon = "✅" if r.is_complete else "⚠️"
                status_text = "완결" if r.is_complete else "누락 지면 발생"
                with st.expander(f"{icon} [{r.issue_identifier}] {status_text} (수집: {len(r.pages_list)}면, 기사: {r.total_articles}개)"):
                    st.markdown(f"**제호:** `{r.masthead or '-'}` | **발행일:** `{r.issue_date or '-'}` | **호수:** `{r.issue_number or '-'}`")
                    st.markdown(f"**수집된 지면 목록:** `{r.pages_list}`")
                    if r.missing_pages:
                        st.error(f"❌ **누락된 지면:** `{r.missing_pages}` (1~{max(r.pages_list) if r.pages_list else 1}면 중 빠짐)")
                    if r.has_date_mismatch:
                        st.warning(f"⚠️ **지면 간 날짜 불일치:** `{r.date_mismatches}`")

    # 서브탭 5: 지면 간 연계 기사 병합 및 검수 확인
    with dist_sub5:
        st.markdown("##### 🔗 지면 간 연속 기사 자동 탐색 및 검수 확인 (Cross-page Story Merger & Verifier)")
        st.caption(
            "배치 작업 완료 시 자동으로 1면에서 다음 면으로 이어지는 기사('3면에 계속')를 정밀 감지하여 통합 완성본으로 결합합니다. "
            "오매칭을 원천 차단하기 위해 **매칭 신뢰도(Confidence) 점수**와 **사유**를 투명하게 제공하며, "
            "검수 확인이 필요한 기사는 별도 표시되어 직접 확인할 수 있습니다."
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

        # 상단 요약 배너
        verified_cnt = audit_data.get("verified_high_count", len(existing_merged))
        need_conf_cnt = audit_data.get("needs_confirmation_count", 0)

        c_stat1, c_stat2, c_stat3 = st.columns(3)
        c_stat1.metric("총 연계 기사", f"{len(existing_merged)}건")
        c_stat2.metric("🟢 안전 자동 승인", f"{verified_cnt}건")
        c_stat3.metric("⚠️ 검수 확인 권장", f"{need_conf_cnt}건")

        if existing_merged:
            records_map = {r.get("headline"): r for r in audit_data.get("records", []) if isinstance(r, dict)}

            st.markdown("---")
            st.markdown("###### 📋 연계 기사 매칭 상세 목록 및 검수 상태")

            for mf in existing_merged:
                # 파일명 및 감사 보고서 매핑
                rec = None
                for k, v in records_map.items():
                    if k and k in mf.stem:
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

                    # 잘못된 연계 시 수동 분리(삭제) 옵션
                    del_col1, del_col2 = st.columns([4, 1])
                    with del_col2:
                        if st.button("🗑️ 잘못된 연계 분리(삭제)", key=f"del_merged_{mf.stem}", help="이 연계 기사가 잘못 묶인 경우 통합본 파일을 안전하게 삭제합니다."):
                            try:
                                mf.unlink()
                                st.toast(f"'{mf.name}' 연계 파일이 삭제되었습니다.")
                                st.rerun()
                            except Exception as ex:
                                st.error(f"삭제 실패: {ex}")
        else:
            st.info("현재 아카이브에 지면 간 연속 기사(예: '3면에 계속')가 아직 감지되지 않았습니다.")

        st.markdown("---")
        if st.button("🔗 전체 아카이브에서 연계 기사 정밀 재탐색 및 안전 재결합", key="btn_run_merger_dist", type="primary"):
            with st.spinner("지면 간 양방향 번호 일치 및 표제 유사도를 정밀 검증 중..."):
                merged_list = find_and_merge_continued_articles(settings.dataset_output_dir)
            if merged_list:
                st.success(f"총 {len(merged_list)}건의 지면 간 연계 기사가 검증·병합되었습니다! (감사 보고서 자동 갱신)")
                st.rerun()
            else:
                st.info("지면 간 연결(continuation) 설정이 포함된 기사 쌍이 없습니다.")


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
        all_manage_tasks = db.get_all_tasks(limit=300)
        if not all_manage_tasks:
            st.info("데이터베이스에 등록된 작업이 없습니다.")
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

            # 단일 작업 삭제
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
        st.markdown("##### 🔀 조건별 일괄 상태 변경")
        with st.form("form_bulk_status_change"):
            b_c1, b_c2 = st.columns(2)
            with b_c1:
                from_status = st.selectbox("변경 전 대상 상태 (From)", options=["failed", "needs_review", "pending", "completed"])
            with b_c2:
                to_status = st.selectbox("변경 후 목표 상태 (To)", options=["pending", "completed", "needs_review", "failed"])

            bulk_submit = st.form_submit_button("일괄 상태 변경 실행", width='stretch')
            if bulk_submit:
                target_records = db.get_tasks_by_status([from_status], limit=1000)
                if not target_records:
                    st.info(f"'{from_status}' 상태의 작업이 존재하지 않습니다.")
                else:
                    t_ids = [t.task_id for t in target_records]
                    up_cnt = db.update_tasks_status(t_ids, to_status)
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

