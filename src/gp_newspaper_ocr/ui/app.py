import os
import sys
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
from gp_newspaper_ocr.orchestrator.db import CheckpointDatabase
from gp_newspaper_ocr.orchestrator.batch_runner import BatchOrchestrator
from gp_newspaper_ocr.orchestrator.continuity import find_and_merge_continued_articles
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
from gp_newspaper_ocr.importer.pdf_importer import import_newspaper_document
from gp_newspaper_ocr.exporter.cms_exporter import (
    generate_cms_article_payload,
    export_dataset_cms_bundle,
    match_article_images,
)
from gp_newspaper_ocr.exporter.catalog import generate_archive_catalog
from gp_newspaper_ocr.search.search_engine import ArticleSearchEngine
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
# 3. 사이드바 네비게이션
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📰 아카이브 관리자")
    st.caption("AI 신문 지면 분해 & CMS 자동화 파이프라인")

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
    c_s1, c_s2 = st.columns(2)
    c_s1.metric("총 지면", f"{stats['total']}장")
    c_s2.metric("처리 완료", f"{stats['completed']}장")

    st.markdown(
        f'<div style="margin-top:6px;">'
        f'<span class="shadcn-badge badge-success">완료: {stats["completed"]}</span> '
        f'<span class="shadcn-badge badge-warning">대기: {stats["pending"]}</span> '
        f'<span class="shadcn-badge badge-danger">실패: {stats["failed"]}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("**빠른 카탈로그 내보내기**")
    if st.button("📊 전체 기사 CSV 생성", use_container_width=True):
        csv_p, _ = generate_archive_catalog(settings.dataset_output_dir)
        st.success(f"생성 완료: `{csv_p.name}`")


# -----------------------------------------------------------------------------
# 4. 상단 shadcn 히어로 헤더
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="shadcn-hero">
        <h1 class="shadcn-hero-title">
            <span>📰 AI Newspaper Archiving & CMS Automation Studio</span>
        </h1>
        <div class="shadcn-hero-desc">
            Gemini 3.8 Flash 기반 초고속 신문 지면 구조화, L자형 다단 기사 복원, 배경 분리 누끼(RGBA PNG) 자산 분리 및 뉴스 CMS 자동 연동
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# 5. 메인 탭 구성
# -----------------------------------------------------------------------------
tab_upload, tab_batch, tab_qa, tab_cms, tab_search, tab_continuity, tab_config = st.tabs([
    "📤 업로드 (PDF/이미지 다중)",
    "🚀 배치 실행 & 모니터링",
    "🔍 시각적 검수 & 데이터 교정",
    "🌐 CMS 기사 배포 & 사진 매칭",
    "🔎 전문 검색 (Search)",
    "🔗 지면 간 연계 기사 (Merger)",
    "⚙️ 시스템 설정 & 프롬프트",
])


# -----------------------------------------------------------------------------
# TAB 1: 업로드 (PDF & 다중 이미지)
# -----------------------------------------------------------------------------
with tab_upload:
    st.markdown("#### 신문 문서 업로드 (PDF 및 다중 이미지 일괄 처리)")
    st.markdown(
        "PDF 파일(호수별 전체 지면) 또는 고해상도 스캔 이미지(JPG/PNG/TIFF)를 드래그하여 업로드하세요. "
        "PDF는 300 DPI 고해상도 지면들로 자동 분할되어 파이프라인에 등록됩니다."
    )

    uploaded_files = st.file_uploader(
        "문서 또는 이미지 파일들을 선택하세요 (PDF, JPG, PNG, TIF 복수 선택 가능)",
        type=["pdf", "jpg", "jpeg", "png", "tif", "tiff"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        st.markdown(f"**선택된 문서: {len(uploaded_files)}개**")

        c_opt1, c_opt2 = st.columns(2)
        with c_opt1:
            use_preproc = st.checkbox("🔍 지면 대비 향상 및 뒷면 비침(Bleed-through) 노이즈 감쇠 전처리 적용", value=True)
        with c_opt2:
            use_mock_flag = st.checkbox("🧪 오프라인 시뮬레이션(Mock) 모드로 빠른 테스트 실행", value=(not bool(settings.gemini_api_key)))

        c_btn1, c_btn2 = st.columns(2)

        # 액션 1: 즉시 분석
        with c_btn1:
            if st.button("🚀 선택한 모든 파일 즉시 AI 분석 & 자산 분리", type="primary", use_container_width=True):
                target_model = "mock" if use_mock_flag else settings.default_model
                engine = GeminiVisionEngine(
                    api_key="MOCK" if use_mock_flag else settings.gemini_api_key,
                    model_name=target_model,
                    mock_mode=use_mock_flag,
                )

                # 파일 분할 및 이미지 목록 추출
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

                        date_str = (res.issue_date or "unknown_date").replace(".", "-").replace("/", "-")
                        p_str = f"p{res.page_num:02d}" if res.page_num else "p01"
                        out_dir = settings.dataset_output_dir / f"{date_str}_{p_str}"

                        save_info = save_page_assets(
                            image=proc_img,
                            page_result=res,
                            output_dir=out_dir,
                            padding_ratio=settings.padding_ratio,
                        )

                        # 검색 색인 추가
                        search_engine.index_page_articles(res, out_dir)

                        # DB 갱신
                        db.register_files([img_path])
                        db.set_task_status(
                            task_id=img_path.stem,
                            status="completed",
                            issue_date=res.issue_date,
                            page_num=res.page_num,
                            output_dir=str(out_dir),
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

        # 액션 2: 큐에만 등록
        with c_btn2:
            if st.button("📥 입력 폴더(data/input)에 저장 및 배치 큐 등록", use_container_width=True):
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
            )
            with st.spinner(f"워커 {settings.max_concurrent_workers}개로 {batch_n}건 처리 중..."):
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

    all_t = db.get_all_tasks(limit=300)
    done_t = [t for t in all_t if t.status == "completed" and t.output_dir]

    if not done_t:
        st.info("검수 가능한 완료 작업이 없습니다.")
    else:
        select_map = {t.task_id: f"[{t.issue_date or '날짜미상'} | {t.page_num or '?'}면] {t.task_id}" for t in done_t}
        chosen_id = st.selectbox("검수 대상 지면:", options=list(select_map.keys()), format_func=lambda k: select_map[k])

        curr_t = next(t for t in done_t if t.task_id == chosen_id)
        out_dir = Path(curr_t.output_dir)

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

                # 시각 자산 갤러리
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
# TAB 7: 파라미터 & 프롬프트 설정 (Settings)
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
