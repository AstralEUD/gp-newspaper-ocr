import os
import sys
import re
import json
import asyncio
from pathlib import Path
from typing import List, Dict, Any, Optional
from PIL import Image
import streamlit as st

# src 디렉토리를 sys.path에 추가하여 패키지 임포트 보장
_src_dir = str(Path(__file__).resolve().parent.parent.parent)
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from gp_newspaper_ocr.models.schemas import PageLayoutResult, Article
from gp_newspaper_ocr.config import settings
from gp_newspaper_ocr.orchestrator.db import CheckpointDatabase, make_task_id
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
import base64
from gp_newspaper_ocr.importer.pdf_importer import import_newspaper_document, extract_pdf_to_images
from gp_newspaper_ocr.exporter.cms_exporter import (
    generate_cms_article_payload,
    export_dataset_cms_bundle,
    match_article_images,
)
from gp_newspaper_ocr.exporter.catalog import generate_archive_catalog
from gp_newspaper_ocr.search.search_engine import ArticleSearchEngine
from gp_newspaper_ocr.engine.verifier import AITextVerifier, OCRCorrectionItem, ArticleVerificationReport
from gp_newspaper_ocr.ui.styles import SHADCN_CSS

# -----------------------------------------------------------------------------
# 1. 페이지 설정 및 shadcn 스타일 주입
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI 신문 지면 아카이빙 스튜디오",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(SHADCN_CSS, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 2. 전역 DB 및 검색 엔진 인스턴스
# -----------------------------------------------------------------------------
@st.cache_resource
def get_db() -> CheckpointDatabase:
    settings.ensure_directories()
    return CheckpointDatabase(settings.checkpoint_db_path)


@st.cache_resource
def get_search_engine() -> ArticleSearchEngine:
    settings.ensure_directories()
    return ArticleSearchEngine(settings.checkpoint_db_path)


db = get_db()
search_engine = get_search_engine()


# -----------------------------------------------------------------------------
# 3. 사이드바 네비게이션 및 로고 장식
# -----------------------------------------------------------------------------
with st.sidebar:
    # 공식 로고 브랜딩
    logo_dir = Path("logo")
    logo_bi = logo_dir / "01 BI 기본형.jpg"
    logo_emblem = logo_dir / "언론사로고.jpg"
    if logo_bi.exists():
        st.image(str(logo_bi), use_container_width=True)
    elif logo_emblem.exists():
        st.image(str(logo_emblem), width=180)

    st.markdown('<div style="text-align:center; font-size:0.82rem; color:#64748b; font-weight:600; margin-top:4px; margin-bottom:12px;">안동대학교 신문방송사 디지털 아카이브</div>', unsafe_allow_html=True)

    st.markdown("---")
    curr_model = st.session_state.get("custom_model", settings.default_model)
    has_key = bool(settings.gemini_api_key)

    st.markdown("**AI 모델 엔진**")
    st.markdown(f"`{curr_model}`")
    if curr_model.startswith("mock"):
        st.markdown('<span class="shadcn-badge badge-secondary">🧪 모의 시뮬레이션 모드</span>', unsafe_allow_html=True)
    elif has_key:
        st.markdown('<span class="shadcn-badge badge-success">🟢 Gemini API 정상 연결</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="shadcn-badge badge-warning">⚠️ API 키 미설정 (Mock 구동)</span>', unsafe_allow_html=True)

    st.markdown("---")
    stats = db.get_stats()
    st.markdown("**배치 큐 현황**")
    c_s1, c_s2, c_s3 = st.columns(3)
    c_s1.metric("총 지면", f"{stats['total']}장")
    c_s2.metric("완료", f"{stats['completed']}장")
    c_s3.metric("재점검", f"{stats.get('needs_review', 0)}장")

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
        st.markdown("**API 토큰 사용량 & 비용**")
        st.metric("누적 토큰", f"{tot_tokens:,} tokens")
        st.caption(f"프롬프트: {usage_sum.get('prompt_tokens', 0):,} / 생성: {usage_sum.get('output_tokens', 0):,}")
        if usage_sum.get("pages"):
            st.caption(f"지면당 평균: **{usage_sum.get('avg_total_tokens_per_page', 0):.0f}** 토큰/지면")

    st.markdown("---")
    st.markdown("**빠른 카탈로그 내보내기**")
    if st.button("📊 전체 기사 CSV 생성", use_container_width=True):
        csv_p, _ = generate_archive_catalog(settings.dataset_output_dir)
        st.success(f"생성 완료: `{csv_p.name}`")

    with st.expander("🏛️ 신문사 공식 로고 자산 (7종)"):
        logo_files = sorted(list(logo_dir.glob("*.jpg")))
        for lf in logo_files:
            st.caption(lf.name)
            st.image(str(lf), use_container_width=True)


# -----------------------------------------------------------------------------
# 4. 상단 shadcn 히어로 헤더 (로고 엠블럼 결합)
# -----------------------------------------------------------------------------
emblem_path = Path("logo/언론사로고.jpg")
if not emblem_path.exists():
    emblem_path = Path("logo/신문사_필봉.jpg")

emblem_html = ""
if emblem_path.exists():
    try:
        with open(emblem_path, "rb") as ef:
            b64_str = base64.b64encode(ef.read()).decode("utf-8")
            emblem_html = f'<img src="data:image/jpeg;base64,{b64_str}" class="logo-emblem-img" alt="신문사 로고" />'
    except Exception:
        pass

st.markdown(
    f"""
    <div class="shadcn-hero">
        <div class="logo-brand-header">
            {emblem_html}
            <div>
                <h1 class="shadcn-hero-title">
                    <span>📰 AI Newspaper Archiving & CMS Automation Studio</span>
                </h1>
                <div class="shadcn-hero-desc">
                    Gemini 3.8 Flash 기반 초고속 신문 지면 구조화, AI 사후 오탈자/오독 자동 교열, 배경 분리 누끼(RGBA PNG) 및 뉴스 CMS 자동 연동
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# 5. 메인 탭 구성
# -----------------------------------------------------------------------------
tab_upload, tab_batch, tab_qa, tab_cms, tab_search, tab_continuity, tab_audit, tab_config = st.tabs([
    "📤 업로드 (PDF/이미지 다중)",
    "🚀 배치 실행 & 모니터링",
    "🔍 시각적 검수 & 데이터 교정",
    "🌐 CMS 기사 배포 & 사진 매칭",
    "🔎 전문 검색 (Search)",
    "🔗 지면 간 연계 기사 (Merger)",
    "📊 호수 완결성 감사 (Audit)",
    "⚙️ 시스템 설정 & 프롬프트",
])


# -----------------------------------------------------------------------------
# TAB 1: 업로드 (PDF & 다중 이미지 & 폴더별)
# -----------------------------------------------------------------------------
with tab_upload:
    st.markdown("#### 신문 문서 수집 및 지면 분할 (폴더별 / PDF / 다중 이미지)")
    st.markdown(
        "로컬 폴더 경로를 지정하여 수십~수백 장의 지면을 일괄 수집하거나, "
        "면별로 분할된 PDF 및 통합 PDF, 고해상도 이미지(JPG/PNG/TIFF)를 업로드하세요."
    )

    up_sub1, up_sub2 = st.tabs([
        "📁 폴더별 일괄 수집 (sample/호수 폴더)",
        "📤 직접 파일 업로드 (PDF 및 이미지)",
    ])

    # -------------------------------------------------------------------------
    # 서브탭 1: 로컬 폴더별 일괄 수집
    # -------------------------------------------------------------------------
    with up_sub1:
        st.markdown("##### 📁 로컬 폴더 경로 지정 및 일괄 색인")
        
        # 기본 감지 폴더 목록 구성
        candidate_folders = []
        if Path("sample").exists():
            candidate_folders.extend([str(p) for p in Path("sample").glob("*") if p.is_dir()])
        if settings.dataset_input_dir.exists():
            candidate_folders.extend([str(p) for p in settings.dataset_input_dir.glob("*") if p.is_dir()])

        default_folder_str = candidate_folders[0] if candidate_folders else "sample/1994.10.18(201호)"

        c_f1, c_f2 = st.columns([3, 1])
        with c_f1:
            target_folder_path = st.text_input("수집 대상 폴더 경로", value=default_folder_str)
        with c_f2:
            if candidate_folders:
                sel_cand = st.selectbox("감지된 폴더 선택", options=["(직접 입력)"] + candidate_folders)
                if sel_cand != "(직접 입력)":
                    target_folder_path = sel_cand

        c_opt1, c_opt2, c_opt3 = st.columns(3)
        with c_opt1:
            folder_preproc = st.checkbox("🔍 지면 대비/노이즈 전처리 적용", value=True, key="f_preproc")
        with c_opt2:
            folder_ai_verify = st.checkbox("🤖 AI 사후 오독·오탈자 자동 교열 적용", value=True, key="f_verify")
        with c_opt3:
            folder_mock = st.checkbox("🧪 Mock 시뮬레이션 모드", value=(not bool(settings.gemini_api_key)), key="f_mock")

        # 폴더 파일 스캔
        scan_folder_p = Path(target_folder_path)
        valid_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".pdf"}

        if scan_folder_p.exists() and scan_folder_p.is_dir():
            found_files = sorted([p for p in scan_folder_p.rglob("*") if p.suffix.lower() in valid_exts and p.is_file()])
            st.caption(f"폴더 내 발견된 문서 파일: **{len(found_files)}개**")

            if found_files:
                preview_list = []
                for p in found_files[:10]:
                    page_hint = "-"
                    p_match = re.search(r'(\d+)\s*면|[pP](\d+)', p.name)
                    if p_match:
                        page_hint = f"{p_match.group(1) or p_match.group(2)}면"
                    
                    pdf_info = "일반 이미지"
                    if p.suffix.lower() == ".pdf":
                        try:
                            import pypdfium2 as pdfium
                            doc = pdfium.PdfDocument(str(p))
                            pdf_info = f"PDF (총 {len(doc)}페이지)"
                        except Exception:
                            pdf_info = "PDF"

                    preview_list.append({
                        "파일명": p.name,
                        "종류": pdf_info,
                        "용량": f"{p.stat().st_size / 1024 / 1024:.2f} MB",
                        "예상 면수": page_hint,
                    })

                st.dataframe(preview_list, use_container_width=True)
                if len(found_files) > 10:
                    st.caption(f"... 외 {len(found_files) - 10}개 파일")

                f_btn1, f_btn2 = st.columns(2)
                with f_btn1:
                    if st.button("🚀 이 폴더의 모든 지면 즉시 AI 분석 & 자산 분리", type="primary", use_container_width=True, key="btn_run_folder"):
                        target_model = "mock" if folder_mock else settings.default_model
                        engine = GeminiVisionEngine(
                            api_key="MOCK" if folder_mock else settings.gemini_api_key,
                            model_name=target_model,
                            mock_mode=folder_mock,
                        )
                        verifier = AITextVerifier(
                            api_key="MOCK" if folder_mock else settings.gemini_api_key,
                            model_name=target_model,
                            mock_mode=folder_mock,
                        )

                        # PDF는 고해상도 지면 이미지로 변환
                        expanded_images: List[Path] = []
                        with st.spinner("지면 문서 준비 및 변환 중..."):
                            for fp in found_files:
                                if fp.suffix.lower() == ".pdf":
                                    extracted = extract_pdf_to_images(fp, settings.dataset_input_dir / "pdf_extracted", file_stem=fp.stem)
                                    expanded_images.extend(extracted)
                                else:
                                    expanded_images.append(fp)

                        st.info(f"총 {len(expanded_images)}개 지면에 대해 AI 분석을 시작합니다.")
                        p_bar = st.progress(0.0)
                        s_text = st.empty()
                        folder_results = []

                        for idx, img_p in enumerate(expanded_images):
                            s_text.text(f"[{idx+1}/{len(expanded_images)}] '{img_p.name}' AI 지면 분석 중...")
                            try:
                                raw_i = Image.open(img_p)
                                proc_i = preprocess_newspaper_page(raw_i) if folder_preproc else raw_i
                                res = engine.analyze_page(proc_i)

                                raw_res = res.model_copy(deep=True)
                                v_sum = None
                                # AI 사후 검증 적용
                                if folder_ai_verify and not folder_mock:
                                    s_text.text(f"[{idx+1}/{len(expanded_images)}] '{img_p.name}' AI 오탈자/오독 자동 교열 중...")
                                    res, v_sum = verifier.verify_page_articles(res)

                                date_str = (res.issue_date or "unknown_date").replace(".", "-").replace("/", "-")
                                p_str = f"p{res.page_num:02d}" if res.page_num else "p01"
                                out_dir = settings.dataset_output_dir / f"{date_str}_{p_str}"

                                save_info = save_page_assets(
                                    image=proc_i,
                                    page_result=res,
                                    output_dir=out_dir,
                                    padding_ratio=settings.padding_ratio,
                                    raw_page_result=raw_res if folder_ai_verify else None,
                                    verification_summary=v_sum,
                                )

                                search_engine.index_page_articles(res, out_dir)
                                db.register_files([img_p])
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

                                folder_results.append({
                                    "파일명": img_p.name,
                                    "발행일": res.issue_date or "-",
                                    "면수": f"{res.page_num}면" if res.page_num else "-",
                                    "기사 수": len(res.articles),
                                    "시각 자산 수": len(res.visual_assets),
                                    "저장 폴더": out_dir.name,
                                })
                            except Exception as e:
                                st.error(f"'{img_p.name}' 처리 실패: {e}")

                            p_bar.progress((idx + 1) / len(expanded_images))

                        s_text.text("폴더 전체 지면 분석 완료!")
                        st.success(f"총 {len(folder_results)}개 지면 분석 및 자산 분리가 완료되었습니다!")
                        st.dataframe(folder_results, use_container_width=True)

                with f_btn2:
                    if st.button("📥 작업 큐(DB)에 일괄 등록 (백그라운드 배치용)", use_container_width=True, key="btn_queue_folder"):
                        cnt = db.register_files(found_files)
                        st.success(f"성공! 총 {cnt}건의 파일이 배치 대기 큐에 등록되었습니다.")
        else:
            st.warning(f"지정한 폴더를 찾을 수 없습니다: `{target_folder_path}`")

    # -------------------------------------------------------------------------
    # 서브탭 2: 직접 파일 업로드 (PDF & 다중 이미지)
    # -------------------------------------------------------------------------
    with up_sub2:
        st.markdown("##### 📤 드래그 & 드롭 개별/복수 파일 업로드")
        uploaded_files = st.file_uploader(
            "문서 또는 이미지 파일들을 선택하세요 (PDF, JPG, PNG, TIF 복수 선택 가능)",
            type=["pdf", "jpg", "jpeg", "png", "tif", "tiff"],
            accept_multiple_files=True,
            key="direct_file_uploader",
        )

        if uploaded_files:
            st.markdown(f"**선택된 문서: {len(uploaded_files)}개**")

            c_opt1, c_opt2, c_opt3 = st.columns(3)
            with c_opt1:
                use_preproc = st.checkbox("🔍 지면 대비/노이즈 전처리 적용", value=True, key="up_preproc")
            with c_opt2:
                up_ai_verify = st.checkbox("🤖 AI 사후 오독·오탈자 자동 교열 적용", value=True, key="up_verify")
            with c_opt3:
                use_mock_flag = st.checkbox("🧪 Mock 모드", value=(not bool(settings.gemini_api_key)), key="up_mock")

            c_btn1, c_btn2 = st.columns(2)

            with c_btn1:
                if st.button("🚀 선택한 모든 파일 즉시 AI 분석 & 자산 분리", type="primary", use_container_width=True, key="btn_run_direct"):
                    target_model = "mock" if use_mock_flag else settings.default_model
                    engine = GeminiVisionEngine(
                        api_key="MOCK" if use_mock_flag else settings.gemini_api_key,
                        model_name=target_model,
                        mock_mode=use_mock_flag,
                    )
                    verifier = AITextVerifier(
                        api_key="MOCK" if use_mock_flag else settings.gemini_api_key,
                        model_name=target_model,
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

                    progress_bar = st.progress(0.0)
                    status_text = st.empty()
                    results_table = []

                    for idx, img_path in enumerate(all_image_paths):
                        status_text.text(f"[{idx+1}/{len(all_image_paths)}] '{img_path.name}' 지면 분석 중...")
                        try:
                            raw_img = Image.open(img_path)
                            proc_img = preprocess_newspaper_page(raw_img) if use_preproc else raw_img
                            res = engine.analyze_page(proc_img)

                            raw_res = res.model_copy(deep=True)
                            v_sum = None
                            if up_ai_verify and not use_mock_flag:
                                status_text.text(f"[{idx+1}/{len(all_image_paths)}] '{img_path.name}' AI 오독 자동 교열 중...")
                                res, v_sum = verifier.verify_page_articles(res)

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
                            db.register_files([img_path])
                            db_tid = make_task_id(img_path)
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
                                "파일명": img_path.name,
                                "발행일": res.issue_date or "-",
                                "면수": f"{res.page_num}면" if res.page_num else "-",
                                "기사 수": len(res.articles),
                                "시각 자산 수": len(res.visual_assets),
                                "저장 폴더": out_dir.name,
                            })

                        except Exception as e:
                            st.error(f"'{img_path.name}' 처리 실패: {e}")

                        progress_bar.progress((idx + 1) / len(all_image_paths))

                    status_text.text("모든 지면 분석 완료!")
                    st.success(f"총 {len(results_table)}개 지면 처리 및 자산 분리 완료!")
                    st.dataframe(results_table, use_container_width=True)

            with c_btn2:
                if st.button("📥 입력 폴더(data/input)에 저장 및 배치 큐 등록", use_container_width=True, key="btn_queue_direct"):
                    registered_count = 0
                    for ufile in uploaded_files:
                        dest = settings.dataset_input_dir / ufile.name
                        with open(dest, "wb") as f:
                            f.write(ufile.getbuffer())
                        imported = import_newspaper_document(dest, settings.dataset_input_dir)
                        registered_count += db.register_files(imported)
                    st.success(f"파일들이 저장되었으며, 총 {registered_count}건의 지면이 대기 큐에 등록되었습니다.")


# ---------------------------------------------------------
# TAB 2: 배치 실행 & 모니터링
# ---------------------------------------------------------
with tab_batch:
    st.markdown("#### 대량 배치 작업 제어기 (최대 4,000장)")

    stats = db.get_stats()
    tot = stats["total"]
    comp = stats["completed"]
    pend = stats["pending"]
    proc = stats["processing"]
    fail = stats["failed"]
    prog_pct = (comp / tot) if tot > 0 else 0.0

    # shadcn 메트릭 카드 4단 그리드
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="shadcn-card"><div class="shadcn-card-title">전체 등록 지면</div><div class="shadcn-card-value">{tot:,}</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="shadcn-card"><div class="shadcn-card-title">처리 완료 (Completed)</div><div class="shadcn-card-value" style="color:#16a34a;">{comp:,}</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="shadcn-card"><div class="shadcn-card-title">처리 대기 (Pending)</div><div class="shadcn-card-value" style="color:#ca8a04;">{pend:,}</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="shadcn-card"><div class="shadcn-card-title">실패 (Failed)</div><div class="shadcn-card-value" style="color:#dc2626;">{fail:,}</div></div>', unsafe_allow_html=True)

    st.progress(prog_pct, text=f"전체 아카이빙 진행률: {prog_pct * 100:.1f}% ({comp}/{tot} 지면)")

    st.markdown("---")
    act_col1, act_col2, act_col3, act_col4 = st.columns(4)

    with act_col1:
        if st.button("📁 data/input 디렉토리 파일 재색인", use_container_width=True):
            scan_target = settings.dataset_input_dir
            if not any(scan_target.iterdir() if scan_target.exists() else []) and Path("sample").exists():
                scan_target = Path("sample")
            if scan_target.exists():
                valid_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".pdf"}
                files = [p for p in scan_target.rglob("*") if p.suffix.lower() in valid_exts and p.is_file()]
                cnt = db.register_files(files)
                st.success(f"{len(files)}개 파일 발견 (신규 큐 등록: {cnt}건)")
                st.rerun()

    with act_col2:
        if st.button("🔄 실패 건만 재시도 큐로 복구", use_container_width=True):
            reset_c = db.reset_failed_tasks()
            st.info(f"실패 건 {reset_c}건이 대기 상태로 복원되었습니다.")
            st.rerun()

    with act_col3:
        batch_n = st.selectbox("배치 실행 수량", options=[5, 10, 25, 50, 100], index=0)

    with act_col4:
        if st.button(f"▶️ 배치 시작 ({batch_n}건 실행)", type="primary", use_container_width=True):
            is_mock = not bool(settings.gemini_api_key)
            engine = GeminiVisionEngine(
                api_key="MOCK" if is_mock else settings.gemini_api_key,
                model_name="mock" if is_mock else settings.default_model,
                mock_mode=is_mock,
            )
            orchestrator = BatchOrchestrator(
                db=db,
                engine=engine,
                max_workers=settings.max_concurrent_workers,
                enable_ai_verification=True,
            )
            with st.spinner(f"워커 {settings.max_concurrent_workers}개로 {batch_n}건 처리 중... (AI 오탈자 자동 교열 적용)"):
                asyncio.run(orchestrator.run_batch(limit=batch_n))
            st.success("배치 처리가 완료되었습니다!")
            st.rerun()

    st.markdown("---")
    st.markdown("##### 최근 작업 큐 상태 (Recent Tasks)")
    tasks = db.get_all_tasks(limit=30)
    if tasks:
        rows = []
        for t in tasks:
            rows.append({
                "작업 ID": t.task_id,
                "상태": t.status,
                "발행일": t.issue_date or "-",
                "면수": f"{t.page_num}면" if t.page_num else "-",
                "재시도": t.retry_count,
                "오류 내용": t.error_message or "-",
                "최종 갱신": t.updated_at[:19].replace("T", " "),
            })
        st.dataframe(rows, use_container_width=True)


# ---------------------------------------------------------
# TAB 3: 시각적 검수 & 데이터 교정
# ---------------------------------------------------------
with tab_qa:
    st.markdown("#### 시각적 검수 및 데이터 인라인 교정 (Human-in-the-Loop QA)")

    all_t = db.get_all_tasks(limit=500)
    done_t = [t for t in all_t if t.status in {"completed", "needs_review"} and t.output_dir]

    f_c1, f_c2 = st.columns([2, 1])
    with f_c1:
        qa_filter = st.radio("필터링:", ["전체 완료 지면", "⚠️ 검수 대기 (needs_review)만"], horizontal=True)
    with f_c2:
        needs_cnt = len([t for t in all_t if t.status == "needs_review"])
        st.markdown(f'<div style="padding-top:8px;"><span class="shadcn-badge badge-warning">검수 대기: {needs_cnt}장</span></div>', unsafe_allow_html=True)

    if qa_filter.startswith("⚠️"):
        done_t = [t for t in done_t if t.status == "needs_review"]

    if not done_t:
        st.info("선택한 필터 조건에 해당하는 지면이 없습니다.")
    else:
        select_map = {
            t.task_id: f"{'⚠️ [재점검 필요] ' if t.status == 'needs_review' else ''}[{t.issue_date or '날짜미상'} | {t.page_num or '?'}면] {t.task_id}"
            for t in done_t
        }
        chosen_id = st.selectbox("검수 대상 지면:", options=list(select_map.keys()), format_func=lambda k: select_map[k])

        curr_t = next(t for t in done_t if t.task_id == chosen_id)
        out_dir = Path(curr_t.output_dir)

        if curr_t.status == "needs_review":
            app_c1, app_c2 = st.columns([3, 1])
            with app_c1:
                st.warning(f"⚠️ **[검수 필요 지면]** 사유: {curr_t.error_message or curr_t.review_notes or 'AI 안전 가드레일 감지 (숫자 또는 원문 손상)'}")
            with app_c2:
                if st.button("✅ 검수 완료 승인", type="primary", use_container_width=True, key=f"btn_approve_{curr_t.task_id}"):
                    db.set_task_status(curr_t.task_id, status="completed", clear_error=True)
                    st.success("지면 상태가 정상(completed)으로 승인되었습니다!")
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
                    use_container_width=True,
                )

        st.markdown("---")
        q_l, q_r = st.columns([1, 1])

        with q_l:
            st.markdown("##### 🖼️ 레이아웃 검출 오버레이")
            mode = st.radio("표시 모드:", ["레이아웃 오버레이 (Overlay)", "스캔 원본 (Original)"], horizontal=True)
            if mode.startswith("레이아웃") and overlay_p.exists():
                st.image(Image.open(overlay_p), caption="AI 레이아웃 검출 (파랑:기사, 초록:사진, 보라:누끼, 주황:광고)", use_container_width=True)
            elif Path(curr_t.file_path).exists():
                st.image(Image.open(curr_t.file_path), caption="스캔 원본 지면", use_container_width=True)

        with q_r:
            st.markdown("##### 📝 기사 메타데이터 검수 및 수정")
            if meta_p.exists():
                with open(meta_p, "r", encoding="utf-8") as f:
                    meta_d = json.load(f)

                arts = meta_d.get("articles", [])
                v_assets = meta_d.get("visual_assets", [])

                if arts:
                    art_opts = [f"[{a.get('id')}] {a.get('headline', '')[:25]}" for a in arts]
                    sel_art_idx = st.selectbox("기사 선택", range(len(arts)), format_func=lambda i: art_opts[i])
                    target_art_d = arts[sel_art_idx]

                    # shadcn 칩 태그
                    st.markdown(
                        f"""
                        <div style="margin-bottom:12px;">
                            <span class="article-meta-chip">🏷️ 제호: {meta_d.get('masthead', '미상')}</span>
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
                    new_body = st.text_area("기사 본문 텍스트", value=target_art_d.get("body_text", ""), height=260)

                    c_sv, c_tx, c_md = st.columns(3)
                    with c_sv:
                        if st.button("💾 수정사항 저장", type="primary", use_container_width=True):
                            target_art_d["headline"] = new_hl
                            target_art_d["subtitle"] = new_sub
                            target_art_d["byline"] = new_byl
                            target_art_d["body_text"] = new_body
                            meta_d["articles"][sel_art_idx] = target_art_d

                            with open(meta_p, "w", encoding="utf-8") as f:
                                json.dump(meta_d, f, ensure_ascii=False, indent=2)

                            up_page = PageLayoutResult.model_validate(meta_d)
                            save_page_assets(Image.open(curr_t.file_path), up_page, out_dir)
                            search_engine.index_page_articles(up_page, out_dir)
                            st.success("수정 사항이 저장 및 검색 색인에 반영되었습니다!")

                    with c_tx:
                        up_page = PageLayoutResult.model_validate(meta_d)
                        up_art = Article.model_validate(target_art_d)
                        st.download_button(
                            label="📄 기사 TXT 받기",
                            data=format_article_txt(up_art, up_page),
                            file_name=f"{target_art_d.get('id')}_{new_hl[:15]}.txt",
                            use_container_width=True,
                        )

                    with c_md:
                        st.download_button(
                            label="📑 기사 Markdown 받기",
                            data=format_article_md(up_art, up_page),
                            file_name=f"{target_art_d.get('id')}_{new_hl[:15]}.md",
                            use_container_width=True,
                        )

                    # -------------------------------------------------------------
                    # AI 텍스트 검증 및 오탈자/오독 자동 교열 섹션
                    # -------------------------------------------------------------
                    st.markdown("---")
                    st.markdown("##### 🤖 AI 텍스트 검증 및 오독 교열 (Gemini 3.8 Flash)")
                    
                    v_col1, v_col2 = st.columns(2)
                    with v_col1:
                        if st.button("🔍 현재 기사 AI 오독 검증 실행", use_container_width=True, key=f"btn_qa_verify_{sel_art_idx}"):
                            with st.spinner("Gemini 3.8 Flash가 문맥과 역사적 고유명사, OCR 활자 오독을 분석 중..."):
                                try:
                                    v_engine = AITextVerifier(
                                        api_key=settings.gemini_api_key,
                                        model_name=settings.default_model,
                                    )
                                    target_art_obj = Article.model_validate(target_art_d)
                                    ctx = f"{meta_d.get('masthead', '')} {meta_d.get('issue_date', '')} {meta_d.get('page_num', '')}면"
                                    v_rep = v_engine.verify_article(target_art_obj, page_context=ctx)
                                    st.session_state[f"qa_verify_rep_{chosen_id}_{target_art_d.get('id')}"] = v_rep
                                    st.rerun()
                                except Exception as ve:
                                    st.error(f"검증 실패: {ve}")

                    with v_col2:
                        if st.button("⚡ 이 지면 전체 기사 일괄 AI 교열 & 자동 저장", use_container_width=True, key="btn_qa_verify_all"):
                            with st.spinner("지면의 모든 기사에 대해 AI 오독 교정을 수행 중..."):
                                try:
                                    v_engine = AITextVerifier(
                                        api_key=settings.gemini_api_key,
                                        model_name=settings.default_model,
                                    )
                                    page_obj = PageLayoutResult.model_validate(meta_d)
                                    up_page_obj, v_summary = v_engine.verify_page_articles(page_obj)
                                    
                                    # 저장
                                    with open(meta_p, "w", encoding="utf-8") as f:
                                        f.write(up_page_obj.model_dump_json(indent=2))
                                    save_page_assets(Image.open(curr_t.file_path), up_page_obj, out_dir)
                                    search_engine.index_page_articles(up_page_obj, out_dir)
                                    st.success(f"일괄 교열 완료! 총 {v_summary.total_articles}개 기사 중 {v_summary.corrected_articles_count}개 기사에서 {v_summary.total_corrections}건 오독 수정됨.")
                                    st.rerun()
                                except Exception as ve:
                                    st.error(f"일괄 검증 실패: {ve}")

                    # 단일 기사 검증 보고서 렌더링
                    rep_key = f"qa_verify_rep_{chosen_id}_{target_art_d.get('id')}"
                    if rep_key in st.session_state:
                        report: ArticleVerificationReport = st.session_state[rep_key]
                        if report.has_corrections:
                            st.markdown(
                                f"""
                                <div class="verification-card has-error">
                                    <div style="font-weight:700; color:#b45309; margin-bottom:6px;">
                                        ⚠️ AI가 {report.corrections_count}건의 OCR 활자 오독 및 오탈자를 탐지했습니다 (신뢰도: {report.confidence_score*100:.0f}%)
                                    </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            for c in report.corrections:
                                st.markdown(
                                    f"""
                                    <div class="verification-diff-row">
                                        <span class="diff-orig">{c.original_snippet}</span>
                                        <span class="diff-arrow">➔</span>
                                        <span class="diff-corr">{c.corrected_snippet}</span>
                                        <span class="diff-reason">({c.reason})</span>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                            st.markdown("</div>", unsafe_allow_html=True)

                            if report.needs_reinspection:
                                st.warning(f"⚠️ 원문 텍스트 심각한 훼손 의심: {report.reinspection_reason or '재점검 권장'}")

                            if st.button("✨ 위 AI 교정본을 본문에 즉시 적용 & 파일 저장", type="primary", use_container_width=True, key=f"btn_apply_v_{target_art_d.get('id')}"):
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
                                st.success("교정본이 성공적으로 적용되어 저장 및 검색 색인에 반영되었습니다!")
                                st.rerun()
                        else:
                            st.markdown(
                                f"""
                                <div class="verification-card">
                                    <span class="shadcn-badge badge-success">✓ 오독/오탈자 없음</span>
                                    <span>해당 기사의 본문 및 제목이 문맥상 자연스럽고 결함이 없습니다. (신뢰도: {report.confidence_score*100:.0f}%)</span>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                if v_assets:
                    st.markdown("---")
                    st.markdown("##### 🎨 분리된 시각 자산 (사진 / 비정형 누끼 PNG)")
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
                                    st.image(Image.open(real_f), caption=f"✨ [누끼/투명PNG] {v_id}", use_container_width=True)
                                    st.markdown('</div>', unsafe_allow_html=True)
                                else:
                                    st.image(Image.open(real_f), caption=f"📷 [{v_it.get('asset_type')}] {v_id}", use_container_width=True)
                                if v_it.get("caption"):
                                    st.caption(f"**캡션:** {v_it.get('caption')}")


# ---------------------------------------------------------
# TAB 4: 🌐 CMS 기사 배포 & 사진 매칭 (NEW!)
# ---------------------------------------------------------
with tab_cms:
    st.markdown("#### 뉴스 웹사이트(CMS) 자동 업로드 및 기사-사진 매칭 스튜디오")
    st.markdown(
        "기사 본문과 사진의 **기하학적 공간 매칭** 결과를 검증하고, "
        "웹 뉴스 사이트에 실제 배포될 완성형 기사 형태로 **실시간 미리보기 및 REST API / Webhook 전송**을 수행합니다."
    )

    if not done_t:
        st.info("분석 완료된 지면이 없습니다.")
    else:
        c_sel_col1, c_sel_col2 = st.columns([1, 1])
        with c_sel_col1:
            cms_chosen_id = st.selectbox("지면 선택:", options=list(select_map.keys()), format_func=lambda k: select_map[k], key="cms_page_select")
        curr_cms_t = next(t for t in done_t if t.task_id == cms_chosen_id)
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

            # 기사-사진 정밀 매칭 수행
            featured_asset, gallery_assets = match_article_images(target_cms_art, cms_page_res, cms_out_dir)
            cms_payload = generate_cms_article_payload(target_cms_art, cms_page_res, cms_out_dir)

            st.markdown("---")

            cms_tab_preview, cms_tab_matching, cms_tab_webhook, cms_tab_bundle = st.tabs([
                "👁️ 웹사이트 실시간 렌더링 미리보기",
                "📐 기사-사진 기하학적 매칭 분석",
                "🚀 Webhook / REST API 배포",
                "📦 대량 CMS 번들 다운로드",
            ])

            # 서브탭 1: 실시간 뉴스 렌더링
            with cms_tab_preview:
                st.markdown(
                    f"""
                    <div class="cms-article-preview">
                        <div style="margin-bottom:12px;">
                            <span class="shadcn-badge badge-default">{target_cms_art.category or '학술/보도'}</span>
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

                # 본문 및 대표 사진 표시
                p_col1, p_col2 = st.columns([1.8, 1])
                with p_col1:
                    st.markdown("##### 📰 기사 본문 (HTML 포맷)")
                    st.markdown(cms_payload.content_html, unsafe_allow_html=True)

                with p_col2:
                    st.markdown("##### 📷 연동 미디어 (CMS Media)")
                    if featured_asset and Path(featured_asset.local_path).exists():
                        st.image(Image.open(featured_asset.local_path), caption=f"[대표 사진] {featured_asset.caption}", use_container_width=True)
                    for ga in gallery_assets:
                        if Path(ga.local_path).exists():
                            st.image(Image.open(ga.local_path), caption=f"[본문 사진] {ga.caption}", use_container_width=True)

            # 서브탭 2: 매칭 분석
            with cms_tab_matching:
                st.markdown("##### 기사-사진 공간 근접성 매칭 판정표")
                matching_report = []
                for v in cms_page_res.visual_assets:
                    is_attached = v.id in target_cms_art.attached_image_ids
                    role = "대표 사진 (Featured)" if featured_asset and featured_asset.asset_id == v.id else (
                        "본문 갤러리 (Inline)" if any(g.asset_id == v.id for g in gallery_assets) else "다른 기사 소속"
                    )
                    matching_report.append({
                        "자산 ID": v.id,
                        "유형": v.asset_type,
                        "형태": v.shape_type,
                        "명시적 연결": "✅ 일치" if is_attached else "근접성 자동 판정",
                        "최종 역할": role,
                        "캡션": v.caption or "-",
                    })
                st.dataframe(matching_report, use_container_width=True)

            # 서브탭 3: Webhook 전송
            with cms_tab_webhook:
                st.markdown("##### CMS REST API / Webhook 자동 발행")
                w_url = st.text_input("Webhook 엔드포인트 URL", value="https://api.your-news-cms.com/v1/articles", help="기사 등록 POST 엔드포인트")
                w_token = st.text_input("API 인증 Bearer Token", type="password")

                c_wh1, c_wh2 = st.columns(2)
                with c_wh1:
                    if st.button("🚀 CMS로 기사 전송 (Publish Post)", type="primary", use_container_width=True):
                        st.info(f"'{target_cms_art.headline}' 기사가 준비되었습니다. 실제 서버 연동 시 HTTP POST 페이로드로 전송됩니다.")
                        st.json(json.loads(cms_payload.model_dump_json()))
                with c_wh2:
                    st.download_button(
                        label="💾 CMS 업로드 JSON 다운로드",
                        data=cms_payload.model_dump_json(indent=2),
                        file_name=f"{cms_payload.slug}.json",
                        mime="application/json",
                        use_container_width=True,
                    )

            # 서브탭 4: 대량 번들
            with cms_tab_bundle:
                st.markdown("##### 전체 기사 일괄 업로드 번들 (Bulk CMS Payload)")
                st.markdown("현재까지 처리된 모든 지면의 기사와 사진 정보를 하나의 통합 JSON 파일로 패키징합니다.")
                if st.button("📦 전체 CMS 벌크 번들 생성 및 다운로드"):
                    bundle_p = export_dataset_cms_bundle(settings.dataset_output_dir)
                    with open(bundle_p, "rb") as bf:
                        st.download_button(
                            label="⬇️ cms_bulk_upload_payload.json 받기",
                            data=bf.read(),
                            file_name="cms_bulk_upload_payload.json",
                            mime="application/json",
                            use_container_width=True,
                        )


# ---------------------------------------------------------
# TAB 5: 🔎 전문 검색 (Search Archive)
# ---------------------------------------------------------
with tab_search:
    st.markdown("#### 신문 기사 전문(Full-Text) 검색 엔진")
    st.markdown("SQLite FTS5 가상 테이블을 활용하여 수만 건의 기사 본문, 표제, 기자명을 0.05초 내로 검색합니다.")

    s_col1, s_col2, s_col3 = st.columns([3, 1, 1])
    with s_col1:
        search_q = st.text_input("검색어 입력 (예: 심포지엄, 대동제, 총학생회, 박 교수)", placeholder="검색할 키워드를 입력하세요...")
    with s_col2:
        search_cat = st.selectbox("기사 분류", ["전체", "학술/보도", "문화/기획", "사설", "보도"], index=0)
    with s_col3:
        search_yr = st.selectbox("발행 연도", ["전체", "1988", "1985", "1980"], index=0)

    if search_q:
        results = search_engine.search(search_q, category=search_cat, year=search_yr)
        st.markdown(f"**검색 결과: {len(results)}건**")

        for r in results:
            st.markdown(
                f"""
                <div class="search-result-card">
                    <div class="search-result-title">{r['headline']}</div>
                    <div class="search-result-meta">
                        <span class="shadcn-badge badge-outline">{r['masthead']} {r['issue_number']}</span>
                        <span class="shadcn-badge badge-secondary">{r['issue_date']} ({r['page_num']}면)</span>
                        <span class="shadcn-badge badge-default">{r['category']}</span>
                        <span>✍️ {r['byline'] or '기자 미상'}</span>
                    </div>
                    <div class="search-result-snippet">
                        {r['highlight_snippet']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            """
            <div style="text-align:center; padding: 40px; color:#71717a;">
                검색어를 입력하시면 하이라이트된 본문과 함께 즉시 검색 결과가 출력됩니다.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    if st.button("🔄 전체 아카이브 검색 색인(FTS5) 전체 재구축"):
        indexed_total = search_engine.index_all_output_pages(settings.dataset_output_dir)
        st.success(f"총 {indexed_total}건의 기사가 전문 검색 색인에 성공적으로 등록되었습니다!")


# ---------------------------------------------------------
# TAB 6: 지면 간 연계 기사 (Cross-page Continuity)
# ---------------------------------------------------------
with tab_continuity:
    st.markdown("#### 지면 간 연속 기사 자동 탐색 및 병합 (Cross-page Story Merger)")
    st.markdown(
        "1면에서 다음 면으로 이어지는 기사('3면에 계속')와 해당 면에서 받아주는 기사('1면에서 계속')를 "
        "자동으로 추적하여 하나의 완전한 통합 기사 파일로 결합합니다."
    )

    if st.button("🔗 전체 아카이브에서 연계 기사 자동 검색 및 결합"):
        merged_list = find_and_merge_continued_articles(settings.dataset_output_dir)
        if merged_list:
            st.success(f"총 {len(merged_list)}건의 지면 간 연계 기사가 성공적으로 병합되었습니다!")
            for item in merged_list:
                with st.expander(f"📖 [{item['from_page']}면 ➔ {item['to_page']}면] {item['headline']}"):
                    st.write(f"**저장 파일:** `{item['file_path']}`")
                    with open(item['file_path'], "r", encoding="utf-8") as f:
                        st.text(f.read())
        else:
            st.info("지면 간 연결(continuation) 설정이 포함된 기사 쌍을 아직 찾지 못했습니다.")


# ---------------------------------------------------------
# TAB 7: 호수 완결성 감사 (Audit Archive Issues)
# ---------------------------------------------------------
with tab_audit:
    st.markdown("#### 호수별 지면 완결성 감사 (Audit & Missing Pages Detection)")
    st.markdown("전체 산출물 지면을 전수 조사하여 호수별 빠진 면(예: 1~8면 중 5면 누락) 및 날짜/호수 불일치를 실시간 진단합니다.")

    if st.button("🔄 아카이브 호수 완결성 정밀 감사 실행", type="primary", key="btn_run_audit"):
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
        st.markdown("##### 호수별 상세 진단 결과")

        for r in audit_reports:
            icon = "✅" if r.is_complete else "⚠️"
            status_text = "완결" if r.is_complete else "누락 지면 발생"
            with st.expander(f"{icon} [{r.issue_identifier}] {status_text} (발견: {len(r.pages_list)}면, 기사: {r.total_articles}개, 사진: {r.total_images}개)"):
                st.markdown(f"**제호:** `{r.masthead or '-'}` | **발행일:** `{r.issue_date or '-'}` | **호수:** `{r.issue_number or '-'}`")
                st.markdown(f"**수집된 지면 목록:** `{r.pages_list}`")
                if r.missing_pages:
                    st.error(f"❌ **누락된 지면:** `{r.missing_pages}` (1~{max(r.pages_list) if r.pages_list else 1}면 중 빠짐)")
                if r.has_date_mismatch:
                    st.warning(f"⚠️ **지면 간 날짜 불일치:** `{r.date_mismatches}`")
                for w in r.warnings:
                    st.caption(f"- {w}")


# ---------------------------------------------------------
# TAB 8: 파라미터 & 프롬프트 설정 (Settings)
# ---------------------------------------------------------
with tab_config:
    st.markdown("#### 시스템 파라미터 및 AI 모델 튜닝")

    with st.form("settings_form"):
        gemini_key = st.text_input(
            "Gemini API Key",
            value=settings.gemini_api_key,
            type="password",
            help="Google AI Studio에서 발급받은 API 키를 입력하세요.",
        )
        model_choice = st.selectbox(
            "AI VLM 모델 선택 (기본: gemini-3.8-flash)",
            options=[
                "gemini-3.8-flash",
                "gemini-2.5-flash",
                "gemini-2.0-flash",
                "gemini-2.0-pro-exp-02-05",
                "mock-simulation",
            ],
            index=0,
        )
        workers = st.slider("배치 동시 작업자 수 (Workers)", min_value=1, max_value=10, value=settings.max_concurrent_workers)
        pad_ratio = st.slider("바운딩 박스 안전 여백 (Padding Ratio %)", min_value=0.0, max_value=0.05, value=settings.padding_ratio, step=0.005)
        retries = st.number_input("최대 재시도 횟수 (Max Retries)", min_value=1, max_value=5, value=settings.max_retries)

        st.divider()
        sys_prompt = st.text_area("시스템 지시문 (System Instructions)", value=SYSTEM_INSTRUCTION, height=220)

        submitted = st.form_submit_button("설정 저장 및 적용")
        if submitted:
            settings.gemini_api_key = gemini_key
            settings.default_model = model_choice
            settings.max_concurrent_workers = workers
            settings.padding_ratio = pad_ratio
            settings.max_retries = int(retries)
            st.session_state["custom_model"] = model_choice

            env_file = Path(".env")
            env_content = (
                f"GEMINI_API_KEY={gemini_key}\n"
                f"DEFAULT_MODEL={model_choice}\n"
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
