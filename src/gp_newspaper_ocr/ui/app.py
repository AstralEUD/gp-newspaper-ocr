import os
import sys
import json
import asyncio
from pathlib import Path
from typing import List, Dict, Any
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
    format_page_transcript,
)
from gp_newspaper_ocr.extractor.preprocessor import preprocess_newspaper_page

# -----------------------------------------------------------------------------
# 1. Streamlit 페이지 설정 및 커스텀 테마 스타일
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="신문 지면 아카이빙 AI 스튜디오",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 세련되고 현대적인 Glassmorphism & Modern Typography CSS 주입
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Pretendard:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Pretendard', -apple-system, BlinkMacSystemFont, system-ui, Roboto, sans-serif;
    }

    /* 상단 헤더 배너 */
    .hero-banner {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 50%, #4F46E5 100%);
        border-radius: 16px;
        padding: 24px 32px;
        color: white;
        margin-bottom: 24px;
        box-shadow: 0 10px 25px -5px rgba(37, 99, 235, 0.25);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        opacity: 0.88;
        margin-top: 6px;
        font-weight: 400;
    }

    /* 카드 스타일 */
    .stat-card {
        background: rgba(255, 255, 255, 0.85);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(226, 232, 240, 0.9);
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .stat-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.08);
    }
    .stat-label {
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
    }
    .stat-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 4px;
    }

    /* 상태 뱃지 */
    .badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .badge-success { background-color: #DEF7EC; color: #03543F; }
    .badge-pending { background-color: #FEF08A; color: #713F12; }
    .badge-failed  { background-color: #FDE8E8; color: #9B1C1C; }
    .badge-active  { background-color: #E1EFFE; color: #1E429F; }

    /* 메타데이터 칩 태그 */
    .meta-chip {
        display: inline-flex;
        align-items: center;
        background: #F1F5F9;
        border: 1px solid #CBD5E1;
        border-radius: 6px;
        padding: 3px 8px;
        font-size: 0.8rem;
        margin-right: 6px;
        margin-bottom: 6px;
        color: #334155;
    }

    /* 누끼(투명 PNG) 체커보드 배경 */
    .checkerboard-preview {
        background-color: #ffffff;
        background-image: linear-gradient(45deg, #e2e8f0 25%, transparent 25%),
                          linear-gradient(-45deg, #e2e8f0 25%, transparent 25%),
                          linear-gradient(45deg, transparent 75%, #e2e8f0 75%),
                          linear-gradient(-45deg, transparent 75%, #e2e8f0 75%);
        background-size: 16px 16px;
        background-position: 0 0, 0 8px, 8px -8px, -8px 0px;
        border-radius: 8px;
        padding: 8px;
        border: 1px solid #CBD5E1;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# 2. 전역 리소스 로더
# -----------------------------------------------------------------------------
@st.cache_resource
def get_db() -> CheckpointDatabase:
    settings.ensure_directories()
    return CheckpointDatabase(settings.checkpoint_db_path)


db = get_db()


# -----------------------------------------------------------------------------
# 3. 사이드바 제어 패널
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📰 아카이브 제어 센터")
    st.caption("AI 기반 신문 지면 및 멀티모달 자산 분리")

    st.markdown("---")

    # 모델 상태
    current_model = st.session_state.get("custom_model", settings.default_model)
    has_api_key = bool(settings.gemini_api_key)

    st.markdown("**AI 모델 정보**")
    st.markdown(f"- 모델: `{current_model}`")
    if current_model.startswith("mock"):
        st.info("🧪 오프라인 모의 시뮬레이션 모드 활성화됨")
    elif has_api_key:
        st.success("🟢 Gemini API 연결됨")
    else:
        st.warning("⚠️ API 키 없음 (Mock 모드로 동작)")

    st.markdown("---")

    # DB 통계
    stats = db.get_stats()
    st.markdown("**📊 큐 현황 요약**")
    col_sb1, col_sb2 = st.columns(2)
    col_sb1.metric("총 등록", f"{stats['total']}장")
    col_sb2.metric("완료", f"{stats['completed']}장")
    st.markdown(
        f"<span class='badge badge-success'>완료: {stats['completed']}</span> "
        f"<span class='badge badge-pending'>대기: {stats['pending']}</span> "
        f"<span class='badge badge-failed'>실패: {stats['failed']}</span>",
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("**📁 디렉토리 경로**")
    st.caption(f"**입력:** `{settings.dataset_input_dir.resolve()}`")
    st.caption(f"**산출물:** `{settings.dataset_output_dir.resolve()}`")


# -----------------------------------------------------------------------------
# 4. 메인 배너
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">
            <span>📰 AI 신문 지면 아카이빙 & 자산 분리 스튜디오</span>
        </div>
        <div class="hero-subtitle">
            Gemini 3.8 Flash 기반 다단/L자형 기사 텍스트 구조화, 비정형 누끼(투명 RGBA PNG) 분리 및 지면 간 기사 연계 시스템
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# 5. 메인 탭 네비게이션
# -----------------------------------------------------------------------------
tab_upload, tab_batch, tab_qa, tab_continuity, tab_config = st.tabs([
    "📤 지면 다중 업로드 & 즉시 분석",
    "🚀 대량 배치 실행 & 큐 모니터링",
    "🔍 시각적 검수 & 데이터 편집 (QA)",
    "🔗 지면 간 연계 기사 (Merger)",
    "⚙️ 파라미터 & 프롬프트 설정",
])


# -----------------------------------------------------------------------------
# TAB 1: 지면 다중 업로드 & 즉시 분석 (Multi-upload & Fast Analysis)
# -----------------------------------------------------------------------------
with tab_upload:
    st.subheader("신문 지면 스캔 이미지 업로드 (다중 파일 지원)")
    st.markdown(
        "여러 장의 신문 지면 스캔본(JPG, PNG, TIF)을 한 번에 드래그하여 업로드하고, "
        "**즉시 일괄 분석**하거나 **작업 대기 큐에 등록**할 수 있습니다."
    )

    uploaded_files = st.file_uploader(
        "신문 지면 파일들을 선택하세요 (복수 선택 가능)",
        type=["jpg", "jpeg", "png", "tif", "tiff"],
        accept_multiple_files=True,
        help="여러 파일을 동시에 선택하거나 폴더에서 끌어다 놓으세요.",
    )

    if uploaded_files:
        st.markdown(f"**선택된 파일: {len(uploaded_files)}개**")

        # 업로드된 파일 미리보기 그리드
        cols = st.columns(min(4, len(uploaded_files)))
        for idx, ufile in enumerate(uploaded_files[:8]):  # 최대 8개까지 썸네일 표시
            col_target = cols[idx % len(cols)]
            with col_target:
                preview_img = Image.open(ufile)
                st.image(preview_img, caption=f"{ufile.name} ({preview_img.size[0]}x{preview_img.size[1]})", use_container_width=True)

        if len(uploaded_files) > 8:
            st.caption(f"...외 {len(uploaded_files) - 8}개 파일이 더 선택되었습니다.")

        st.markdown("---")

        # 전처리 옵션 체크박스
        c_opt1, c_opt2 = st.columns(2)
        with c_opt1:
            use_preprocess = st.checkbox("🔍 지면 스캔 대비 향상 및 뒷면 비침(Bleed-through) 노이즈 감쇠 전처리 적용", value=True)
        with c_opt2:
            force_mock = st.checkbox("🧪 오프라인 모의 시뮬레이션(Mock) 모드로 빠른 테스트 실행", value=(not bool(settings.gemini_api_key)))

        c_act1, c_act2 = st.columns([1, 1])

        # 액션 1: 즉시 일괄 분석
        with c_act1:
            if st.button("🚀 선택한 모든 이미지 즉시 일괄 분석 (Direct Batch)", type="primary", use_container_width=True):
                target_model = "mock" if force_mock else settings.default_model
                engine = GeminiVisionEngine(
                    api_key="MOCK" if force_mock else settings.gemini_api_key,
                    model_name=target_model,
                    mock_mode=force_mock,
                )

                progress_bar = st.progress(0.0)
                status_text = st.empty()
                results_summary = []

                for i, ufile in enumerate(uploaded_files):
                    status_text.text(f"[{i+1}/{len(uploaded_files)}] '{ufile.name}' 분석 중...")
                    try:
                        raw_image = Image.open(ufile)
                        proc_image = preprocess_newspaper_page(raw_image) if use_preprocess else raw_image

                        # VLM 분석 실행
                        page_result = engine.analyze_page(proc_image)

                        # 폴더명 결정
                        date_str = (page_result.issue_date or "unknown_date").replace(".", "-").replace("/", "-")
                        page_num_str = f"p{page_result.page_num:02d}" if page_result.page_num else "p01"
                        out_dir = settings.dataset_output_dir / f"{date_str}_{page_num_str}"

                        save_info = save_page_assets(
                            image=proc_image,
                            page_result=page_result,
                            output_dir=out_dir,
                            padding_ratio=settings.padding_ratio,
                        )

                        # DB에도 완료 등록
                        db.register_files([Path(ufile.name)])
                        task_id = Path(ufile.name).stem
                        db.set_task_status(
                            task_id=task_id,
                            status="completed",
                            issue_date=page_result.issue_date,
                            page_num=page_result.page_num,
                            output_dir=str(out_dir),
                        )

                        results_summary.append({
                            "파일명": ufile.name,
                            "발행일": page_result.issue_date or "-",
                            "면수": page_result.page_num or "-",
                            "기사 수": len(page_result.articles),
                            "시각 자산 수": len(page_result.visual_assets),
                            "저장 경로": out_dir.name,
                        })

                    except Exception as e:
                        st.error(f"'{ufile.name}' 분석 실패: {e}")

                    progress_bar.progress((i + 1) / len(uploaded_files))

                status_text.text("모든 업로드 파일의 분석이 완료되었습니다!")
                st.success(f"총 {len(results_summary)}개 지면 분석 및 자산 분리 완료!")
                st.dataframe(results_summary, use_container_width=True)

        # 액션 2: 입력 폴더에 저장 및 작업 큐 등록
        with c_act2:
            if st.button("📥 입력 폴더(data/input)에 일괄 저장 및 큐 등록", use_container_width=True):
                saved_paths = []
                for ufile in uploaded_files:
                    dest = settings.dataset_input_dir / ufile.name
                    with open(dest, "wb") as f:
                        f.write(ufile.getbuffer())
                    saved_paths.append(dest)

                added_count = db.register_files(saved_paths)
                st.success(f"파일 {len(saved_paths)}개를 `data/input`에 저장하였고, {added_count}건을 대기 큐에 등록했습니다.")
                st.info("이제 '🚀 대량 배치 실행 & 큐 모니터링' 탭에서 백그라운드로 처리할 수 있습니다.")


# ---------------------------------------------------------
# TAB 2: 대량 배치 실행 & 큐 모니터링 (Batch Runner)
# ---------------------------------------------------------
with tab_batch:
    st.subheader("대량 신문 지면 배치 처리 파이프라인 (최대 4,000장)")

    stats = db.get_stats()
    tot = stats["total"]
    comp = stats["completed"]
    pend = stats["pending"]
    proc = stats["processing"]
    fail = stats["failed"]

    p_val = (comp / tot) if tot > 0 else 0.0

    # 현황 메트릭 카드
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.markdown(f'<div class="stat-card"><div class="stat-label">총 작업 지면</div><div class="stat-value">{tot:,}</div></div>', unsafe_allow_html=True)
    m2.markdown(f'<div class="stat-card"><div class="stat-label">완료 (Done)</div><div class="stat-value" style="color:#059669;">{comp:,}</div></div>', unsafe_allow_html=True)
    m3.markdown(f'<div class="stat-card"><div class="stat-label">대기 (Pending)</div><div class="stat-value" style="color:#D97706;">{pend:,}</div></div>', unsafe_allow_html=True)
    m4.markdown(f'<div class="stat-card"><div class="stat-label">처리중 (Active)</div><div class="stat-value" style="color:#2563EB;">{proc:,}</div></div>', unsafe_allow_html=True)
    m5.markdown(f'<div class="stat-card"><div class="stat-label">실패 (Failed)</div><div class="stat-value" style="color:#DC2626;">{fail:,}</div></div>', unsafe_allow_html=True)

    st.markdown("<div style='margin-top:16px;'></div>", unsafe_allow_html=True)
    st.progress(p_val, text=f"전체 처리 진행률: {p_val * 100:.1f}% ({comp}/{tot})")

    st.markdown("---")

    b_col1, b_col2, b_col3, b_col4 = st.columns(4)

    with b_col1:
        if st.button("📁 data/input 디렉토리 파일 재색인", use_container_width=True):
            input_dir = settings.dataset_input_dir
            if input_dir.exists():
                valid_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
                files = [p for p in input_dir.glob("*") if p.suffix.lower() in valid_exts]
                added = db.register_files(files)
                st.success(f"{len(files)}개 파일 스캔 완료 (신규 큐 등록: {added}건)")
                st.rerun()

    with b_col2:
        if st.button("🔄 실패 건만 재시도 큐로 복구", use_container_width=True):
            cnt = db.reset_failed_tasks()
            st.info(f"실패 건 {cnt}건이 대기 상태로 재설정되었습니다.")
            st.rerun()

    with b_col3:
        batch_limit = st.selectbox("배치 처리 건수", options=[5, 10, 20, 50, 100], index=0)

    with b_col4:
        if st.button(f"▶️ 배치 시작 (다음 {batch_limit}건 실행)", type="primary", use_container_width=True):
            use_mock_flag = not bool(settings.gemini_api_key)
            engine = GeminiVisionEngine(
                api_key="MOCK" if use_mock_flag else settings.gemini_api_key,
                model_name="mock" if use_mock_flag else settings.default_model,
                mock_mode=use_mock_flag,
            )
            orchestrator = BatchOrchestrator(
                db=db,
                engine=engine,
                max_workers=settings.max_concurrent_workers,
            )
            with st.spinner(f"동시 워커 {settings.max_concurrent_workers}개로 배치 처리 중..."):
                asyncio.run(orchestrator.run_batch(limit=batch_limit))
            st.success("배치 처리가 완료되었습니다!")
            st.rerun()

    st.markdown("---")
    st.subheader("최근 처리 작업 목록 (Recent Tasks)")
    recent_tasks = db.get_all_tasks(limit=40)
    if recent_tasks:
        table_rows = []
        for t in recent_tasks:
            status_badge = (
                f"<span class='badge badge-success'>완료</span>" if t.status == "completed" else
                f"<span class='badge badge-failed'>실패</span>" if t.status == "failed" else
                f"<span class='badge badge-active'>진행중</span>" if t.status == "processing" else
                f"<span class='badge badge-pending'>대기</span>"
            )
            table_rows.append({
                "작업 ID": t.task_id,
                "상태": t.status,
                "발행일": t.issue_date or "-",
                "면수": f"{t.page_num}면" if t.page_num else "-",
                "재시도": t.retry_count,
                "오류 내용": t.error_message or "-",
                "최종 갱신": t.updated_at[:19].replace("T", " "),
            })
        st.dataframe(table_rows, use_container_width=True)
    else:
        st.info("등록된 작업이 없습니다.")


# ---------------------------------------------------------
# TAB 3: 시각적 검수 & 데이터 편집 (Visual QA & Reviewer)
# ---------------------------------------------------------
with tab_qa:
    st.subheader("시각적 검수 및 데이터 편집기 (Human-in-the-Loop QA)")
    st.markdown("추출된 레이아웃 오버레이와 원본 이미지를 비교하고, 각 기사의 메타데이터 및 본문 텍스트를 즉석 수정 및 다운로드합니다.")

    all_tasks = db.get_all_tasks(limit=300)
    completed_tasks = [t for t in all_tasks if t.status == "completed" and t.output_dir]

    if not completed_tasks:
        st.info("검수 가능한 완료 작업이 없습니다. 먼저 상단에서 지면을 분석해주세요.")
    else:
        task_options = {t.task_id: f"[{t.issue_date or '날짜미상'} | {t.page_num or '?'}면] {t.task_id}" for t in completed_tasks}
        selected_id = st.selectbox("검수할 신문 지면 선택:", options=list(task_options.keys()), format_func=lambda k: task_options[k])

        curr_task = next(t for t in completed_tasks if t.task_id == selected_id)
        out_dir = Path(curr_task.output_dir)

        meta_file = out_dir / "page_meta.json"
        overlay_file = out_dir / "debug_overlay.jpg"
        full_transcript_file = out_dir / "page_full_transcript.txt"

        # 상단 액션 바: 전체 ZIP 다운로드
        qa_top1, qa_top2 = st.columns([3, 1])
        with qa_top1:
            st.markdown(f"**산출물 디렉토리:** `{out_dir}`")
        with qa_top2:
            zip_file_path = create_page_zip(out_dir)
            with open(zip_file_path, "rb") as zf:
                st.download_button(
                    label="📦 전체 자산 ZIP 다운로드",
                    data=zf.read(),
                    file_name=f"{out_dir.name}_archive.zip",
                    mime="application/zip",
                    use_container_width=True,
                )

        st.markdown("---")

        qa_col_left, qa_col_right = st.columns([1, 1])

        # 좌측: 원본 및 오버레이 시각화
        with qa_col_left:
            st.markdown("#### 🖼️ 지면 레이아웃 분석 뷰어")
            view_mode = st.radio("표시 모드:", ["레이아웃 오버레이 (Overlay)", "스캔 원본 (Original)"], horizontal=True)

            if view_mode.startswith("레이아웃") and overlay_file.exists():
                st.image(Image.open(overlay_file), caption="AI 검출 레이아웃 (파랑:기사, 초록:사진, 보라:누끼, 주황:광고)", use_container_width=True)
            elif Path(curr_task.file_path).exists():
                st.image(Image.open(curr_task.file_path), caption="스캔 원본 지면", use_container_width=True)
            else:
                st.warning("이미지 파일을 찾을 수 없습니다.")

        # 우측: 추출 데이터 검수 & 텍스트 편집기
        with qa_col_right:
            st.markdown("#### 📝 기사 아카이브 검수 및 텍스트 편집")

            if meta_file.exists():
                with open(meta_file, "r", encoding="utf-8") as f:
                    meta_dict = json.load(f)

                articles = meta_dict.get("articles", [])
                visual_assets = meta_dict.get("visual_assets", [])

                if articles:
                    art_choices = [f"[{a.get('id')}] {a.get('headline', '')[:25]}" for a in articles]
                    chosen_idx = st.selectbox("검수할 기사 선택", range(len(articles)), format_func=lambda i: art_choices[i])
                    art_data = articles[chosen_idx]

                    # 메타데이터 칩 태그 표시
                    st.markdown(
                        f"""
                        <div>
                            <span class="meta-chip">🏷️ 제호: <b>{meta_dict.get('masthead', '미상')}</b></span>
                            <span class="meta-chip">📅 발행일: <b>{meta_dict.get('issue_date', '미상')}</b></span>
                            <span class="meta-chip">📰 호수: <b>{meta_dict.get('issue_number', '미상')}</b></span>
                            <span class="meta-chip">📄 면수: <b>{meta_dict.get('page_num', '1')}면</b></span>
                            <span class="meta-chip">📂 분류: <b>{art_data.get('category', '일반')}</b></span>
                            <span class="meta-chip">✍️ 기자: <b>{art_data.get('byline', '미상')}</b></span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    # 텍스트 인라인 편집
                    edit_headline = st.text_input("기사 제목(Headline)", value=art_data.get("headline", ""))
                    edit_subtitle = st.text_input("기사 부제(Subtitle)", value=art_data.get("subtitle", "") or "")
                    edit_byline = st.text_input("담당 기자(Byline)", value=art_data.get("byline", "") or "")
                    edit_body = st.text_area("기사 본문 텍스트 (순서 결합됨)", value=art_data.get("body_text", ""), height=280)

                    c_save, c_dl_txt, c_dl_md = st.columns([1, 1, 1])

                    # 수정 저장 버튼
                    with c_save:
                        if st.button("💾 기사 수정사항 저장", type="primary", use_container_width=True):
                            art_data["headline"] = edit_headline
                            art_data["subtitle"] = edit_subtitle
                            art_data["byline"] = edit_byline
                            art_data["body_text"] = edit_body
                            meta_dict["articles"][chosen_idx] = art_data

                            # page_meta.json 갱신
                            with open(meta_file, "w", encoding="utf-8") as f:
                                json.dump(meta_dict, f, ensure_ascii=False, indent=2)

                            # Pydantic 재구성하여 txt/md 재저장
                            updated_page = PageLayoutResult.model_validate(meta_dict)
                            save_page_assets(Image.open(curr_task.file_path), updated_page, out_dir)

                            st.success("수정 사항이 메타데이터 및 개별 기사 텍스트 파일에 반영되었습니다!")

                    # 개별 TXT 다운로드
                    with c_dl_txt:
                        temp_page = PageLayoutResult.model_validate(meta_dict)
                        temp_art = Article.model_validate(art_data)
                        st.download_button(
                            label="📄 기사 TXT 다운로드",
                            data=format_article_txt(temp_art, temp_page),
                            file_name=f"{art_data.get('id')}_{edit_headline[:15]}.txt",
                            mime="text/plain",
                            use_container_width=True,
                        )

                    # 개별 MD 다운로드
                    with c_dl_md:
                        st.download_button(
                            label="📑 기사 Markdown 다운로드",
                            data=format_article_md(temp_art, temp_page),
                            file_name=f"{art_data.get('id')}_{edit_headline[:15]}.md",
                            mime="text/markdown",
                            use_container_width=True,
                        )

                # 시각 자산 (사진 / 비정형 누끼 삽화) 갤러리
                if visual_assets:
                    st.markdown("---")
                    st.markdown("#### 🎨 분리된 시각 자산 (사진 / 누끼 투명 PNG)")
                    v_cols = st.columns(min(3, len(visual_assets)))
                    for v_idx, ast_item in enumerate(visual_assets):
                        v_col = v_cols[v_idx % len(v_cols)]
                        with v_col:
                            ast_id = ast_item.get("id")
                            is_irregular = (ast_item.get("shape_type") == "irregular")
                            png_f = out_dir / "visual_assets" / f"{ast_id}_{ast_item.get('asset_type')}.png"
                            jpg_f = out_dir / "visual_assets" / f"{ast_id}_{ast_item.get('asset_type')}.jpg"

                            # 루트 폴더 대체 확인
                            if not png_f.exists(): png_f = out_dir / f"{ast_id}.png"
                            if not jpg_f.exists(): jpg_f = out_dir / f"{ast_id}.jpg"

                            target_asset_file = png_f if png_f.exists() else jpg_f
                            if target_asset_file.exists():
                                if is_irregular:
                                    st.markdown(f'<div class="checkerboard-preview">', unsafe_allow_html=True)
                                    st.image(Image.open(target_asset_file), caption=f"✨ [누끼/투명PNG] {ast_id}", use_container_width=True)
                                    st.markdown('</div>', unsafe_allow_html=True)
                                else:
                                    st.image(Image.open(target_asset_file), caption=f"📷 [{ast_item.get('asset_type')}] {ast_id}", use_container_width=True)

                                if ast_item.get("caption"):
                                    st.caption(f"**캡션:** {ast_item.get('caption')}")


# ---------------------------------------------------------
# TAB 4: 지면 간 연계 기사 (Cross-page Continuity)
# ---------------------------------------------------------
with tab_continuity:
    st.subheader("지면 간 연속 기사 자동 탐색 및 병합 (Cross-page Story Merger)")
    st.markdown(
        "1면에서 다음 면으로 이어지는 기사('3면에 계속')와 해당 면에서 받아주는 기사('1면에서 계속')를 "
        "자동으로 추적하여 하나의 완전한 기사 파일로 결합합니다."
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
# TAB 5: 파라미터 & 프롬프트 설정 (Settings)
# ---------------------------------------------------------
with tab_config:
    st.subheader("시스템 및 파이프라인 파라미터 튜닝")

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
            help="사용할 Gemini VLM 모델을 선택합니다.",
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

            # .env 파일 저장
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
