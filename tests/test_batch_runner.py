import asyncio
import json
from pathlib import Path

import httpx
import pytest
from PIL import Image

from gp_newspaper_ocr.engine.gemini_client import (
    GeminiVisionEngine,
    format_exception_detail,
    is_transient_api_error,
)
from gp_newspaper_ocr.engine.verifier import AITextVerifier, ArticleVerificationReport, OCRCorrectionItem
from gp_newspaper_ocr.exporter.cms_exporter import (
    export_dataset_cms_bundle,
    generate_cms_article_payload,
)
from gp_newspaper_ocr.exporter.static_site_generator import generate_static_archive_website
from gp_newspaper_ocr.extractor.hanja_utils import annotate_hanja_with_hangul
from gp_newspaper_ocr.extractor.image_utils import save_page_assets, save_page_text_assets
from gp_newspaper_ocr.models.schemas import (
    Article,
    Box,
    ContinuationInfo,
    ImageAsset,
    LayoutSegment,
    PageLayoutResult,
    Point,
)
from gp_newspaper_ocr.orchestrator.auditor import audit_archive_issues
from gp_newspaper_ocr.orchestrator.batch_runner import BatchOrchestrator
from gp_newspaper_ocr.orchestrator.db import CheckpointDatabase
from gp_newspaper_ocr.search.search_engine import ArticleSearchEngine


def test_empty_read_timeout_detection_and_formatting():
    exc = httpx.ReadTimeout("")
    assert is_transient_api_error(exc) is True
    assert format_exception_detail(exc) == "ReadTimeout"

    exc2 = asyncio.TimeoutError()
    assert is_transient_api_error(exc2) is True
    assert format_exception_detail(exc2) == "TimeoutError"


def test_continuation_from_page_priority():
    assert ContinuationInfo(direction="1면에서 계속", target_page="1면").direction == "from_page"
    assert ContinuationInfo(direction="이전 면에서 이어짐", target_page=1).direction == "from_page"
    assert ContinuationInfo(direction="3면에 계속", target_page=3).direction == "to_page"
    assert ContinuationInfo(direction="from_page", target_page=1).direction == "from_page"


def test_hanja_preserves_contextual_readings_without_clobbering():
    assert annotate_hanja_with_hangul("金大中(김대중) 후보") == "金大中(김대중) 후보"
    assert annotate_hanja_with_hangul("金(김) 총장") == "金(김) 총장"
    assert annotate_hanja_with_hangul("1988年(년) 十月(시월) 六月(유월)") == "1988年(년) 十月(시월) 六月(유월)"
    assert annotate_hanja_with_hangul("不實(부실) 공사") == "不實(부실) 공사"
    # OCR 오독 괄호 교정 기능은 유지
    assert annotate_hanja_with_hangul("心理檢査의 原理(원이)") == "心理檢査(심리검사)의 原理(원리)"


def test_verifier_soft_flag_vs_hard_block():
    verifier = AITextVerifier(mock_mode=True)
    art = Article(
        id="art_1",
        headline="대학 심포지엄",
        body_text="이날 대합의 교수들은 [판독불가] 주제를 논의했다.",
    )
    soft_rep = ArticleVerificationReport(
        article_id="art_1",
        original_headline=art.headline,
        verified_headline=art.headline,
        original_body_text=art.body_text,
        verified_body_text="이날 대학의 교수들은 [판독불가] 주제를 논의했다.",
        has_corrections=True,
        corrections_count=1,
        corrections=[
            OCRCorrectionItem(
                original_snippet="대합의",
                corrected_snippet="대학의",
                reason="오독 교정",
            )
        ],
        confidence_score=0.95,
    )
    sanitized = verifier._sanitize_report(soft_rep, art)
    assert sanitized.needs_reinspection is True
    assert sanitized.hard_block is False

    updated, corr_arts, total_corrs = verifier._apply_safe_updates([art], [sanitized])
    assert corr_arts == 1
    assert total_corrs == 1
    assert "대학의" in updated[0].body_text

    # 숫자 변조는 hard_block=True -> 원문 보존 및 수정 건수 미집계
    num_art = Article(id="art_2", headline="인원", body_text="참석자 100명")
    num_rep = ArticleVerificationReport(
        article_id="art_2",
        original_headline="인원",
        verified_headline="인원",
        original_body_text="참석자 100명",
        verified_body_text="참석자 200명",
        has_corrections=True,
        corrections_count=1,
        corrections=[
            OCRCorrectionItem(original_snippet="100명", corrected_snippet="200명", reason="추정")
        ],
        confidence_score=0.95,
    )
    sanitized_num = verifier._sanitize_report(num_rep, num_art)
    assert sanitized_num.hard_block is True
    updated_num, corr_arts_n, total_corrs_n = verifier._apply_safe_updates([num_art], [sanitized_num])
    assert updated_num[0].body_text == "참석자 100명"
    assert corr_arts_n == 0
    assert total_corrs_n == 0


@pytest.mark.anyio
async def test_batch_runner_recovers_stuck_and_survives_verifier_timeout(tmp_path: Path, monkeypatch):
    in_dir = tmp_path / "input"
    out_dir = tmp_path / "output"
    in_dir.mkdir()
    out_dir.mkdir()

    img_path = in_dir / "1979.05.28(1호)_1면.jpg"
    Image.new("RGB", (400, 500), (245, 245, 240)).save(img_path, format="JPEG")

    db = CheckpointDatabase(out_dir / "state.sqlite")
    db.register_files([img_path])
    tid = db.get_pending_tasks()[0].task_id
    # 비정상 중단된 processing 상태 시뮬레이션
    db.set_task_status(tid, status="processing")

    class FakeEngine(GeminiVisionEngine):
        def __init__(self):
            super().__init__(api_key="real-key", model_name="gemini-4-hydrogen", mock_mode=False)
            self.mock_mode = False

        async def analyze_page_async(self, *args, **kwargs):
            res = PageLayoutResult(
                issue_date="1979-05-28",
                page_num=1,
                issue_number="제1호",
                masthead="안동대학보",
                articles=[
                    Article(
                        id="art_01",
                        headline="창간사",
                        layout_segments=[LayoutSegment(seq=1, box=Box(ymin=100, xmin=100, ymax=300, xmax=300))],
                        body_text="본교 창간을 기념하여 학보를 발간한다.",
                    )
                ],
            )
            res._usage = {"prompt_tokens": 100, "output_tokens": 50, "total_tokens": 150}
            return res

    class HangingVerifier:
        model_name = "k-exaone_v2.5"
        exaone_reasoning_effort = "low"
        custom_system_prompt = None
        exaone_api_key = "test-key"
        mock_mode = False
        last_usage = None

        async def verify_page_articles_batch_async(self, *args, **kwargs):
            await asyncio.sleep(5.0)
            raise AssertionError("should have timed out")

        async def aclose(self):
            pass

    logs = []
    orch = BatchOrchestrator(
        db=db,
        engine=FakeEngine(),
        max_workers=1,
        enable_ai_verification=True,
        verifier_model="k-exaone_v2.5",
        reocr_mode="off",
        verifier_page_timeout_sec=0.1,
        output_dir=out_dir,
        log_callback=logs.append,
    )
    # 최소 타임아웃 30초 클램핑을 테스트용으로 짧게 덮어쓰기
    orch.verifier_page_timeout_sec = 0.05
    orch._verifier = HangingVerifier()
    monkeypatch.setattr(orch, "_get_verifier", lambda: orch._verifier)

    summary = await orch.run_batch(auto_dedup=False, auto_merge_continuity=False, auto_recover_stuck=True)
    assert summary["total"] == 1
    assert summary["success"] == 1

    rec = db.get_task(tid)
    assert rec is not None
    assert rec.status == "needs_review"
    assert "시간 초과" in (rec.review_notes or "")
    assert rec.output_dir is not None
    assert (Path(rec.output_dir) / "page_meta.json").exists()
    # FTS5가 주입된 db.db_path에 정상 색인되었는지 확인
    se = ArticleSearchEngine(db.db_path)
    assert len(se.search("창간사")) == 1


@pytest.mark.anyio
async def test_exaone_permanent_401_fails_fast_without_per_article_fallback(monkeypatch):
    call_count = {"n": 0}

    class FakeResp401:
        status_code = 401
        headers = {}
        text = '{"error": "unauthorized"}'

        def raise_for_status(self):
            req = httpx.Request("POST", "https://api.exaone.ai/v1/chat/completions")
            raise httpx.HTTPStatusError("401 Unauthorized", request=req, response=self)

    class FakeAsyncClient401:
        def __init__(self, *args, **kwargs):
            self.is_closed = False

        async def post(self, *args, **kwargs):
            call_count["n"] += 1
            return FakeResp401()

        async def aclose(self):
            self.is_closed = True

    monkeypatch.setattr("gp_newspaper_ocr.engine.verifier.httpx.AsyncClient", FakeAsyncClient401)
    verifier = AITextVerifier(model_name="k-exaone_v2.5", exaone_api_key="bad-key")
    page = PageLayoutResult(
        issue_date="1979-05-28",
        page_num=1,
        articles=[
            Article(id=f"art_{i}", headline=f"기사 {i}", body_text="본문 텍스트입니다.")
            for i in range(6)
        ],
    )
    with pytest.raises(httpx.HTTPStatusError):
        await verifier.verify_page_articles_batch_async(page)
    # 영구 401 오류는 1회 호출 후 즉시 중단되어야 함 (개별 기사 폴백 폭증 금지)
    assert call_count["n"] == 1
    await verifier.aclose()


def test_search_mixed_short_long_tokens_hanja_fallback_and_orphan_cleanup(tmp_path: Path):
    db_path = tmp_path / "search.sqlite"
    engine = ArticleSearchEngine(db_path)

    p1_dir = tmp_path / "1988-05-15_p01"
    p1_dir.mkdir()
    page1 = PageLayoutResult(
        issue_date="1988-05-15",
        page_num=1,
        articles=[
            Article(id="a1", headline="총장 심포지엄 개막", body_text="총장이 학술 심포지엄에서 연설했다."),
            Article(id="a2", headline="학생 심포지엄 개막", body_text="학생들이 학술 심포지엄을 열었다."),
            Article(id="a3", headline="총학생회 선거", body_text="총학생회 선거가 진행됐다."),
        ],
    )
    (p1_dir / "page_meta.json").write_text(page1.model_dump_json(), encoding="utf-8")

    p2_dir = tmp_path / "1988-05-15_p02"
    p2_dir.mkdir()
    page2 = PageLayoutResult(
        issue_date="1988-05-15",
        page_num=2,
        articles=[Article(id="b1", headline="삭제될 기사", body_text="곧 삭제될 내용입니다.")],
    )
    (p2_dir / "page_meta.json").write_text(page2.model_dump_json(), encoding="utf-8")

    engine.index_all_output_pages(tmp_path)

    # 2글자("총장") + 4글자("심포지엄") 혼합 질의 시 "총장" 조건이 누락되지 않아야 함
    mixed = engine.search("총장 심포지엄")
    assert [r["article_id"] for r in mixed] == ["a1"]

    # 순수 한자 질의("總學生會")로 한글만 있는 기사("총학생회") 검색 폴백 검증
    hanja_res = engine.search("總學生會")
    assert any(r["article_id"] == "a3" for r in hanja_res)

    # 지면 삭제 후 재구축 시 고아 레코드 제거 검증
    (p2_dir / "page_meta.json").unlink()
    engine.index_all_output_pages(tmp_path)
    assert engine.search("삭제될") == []


def test_cms_https_url_timestamp_and_image_utils_fixes(tmp_path: Path):
    out_dir = tmp_path / "1988-05-15_p01"
    img = Image.new("RGB", (400, 400), (240, 240, 240))
    page = PageLayoutResult(
        issue_date="1988-05-15",
        page_num=1,
        articles=[
            Article(
                id="art_01",
                headline="초기 표제",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=10, xmin=10, ymax=200, xmax=200))],
                body_text="첫 문단\n둘째 문단",
                attached_image_ids=["img_nukki"],
            )
        ],
        visual_assets=[
            ImageAsset(
                id="img_nukki",
                asset_type="illustration",
                shape_type="irregular",
                polygon=[Point(x=100, y=100), Point(x=300, y=100), Point(x=200, y=300)],
                caption="누끼",
            )
        ],
    )
    res = save_page_assets(img, page, out_dir)
    # irregular 누끼 PNG가 saved_files에 중복 기록되지 않아야 함
    assert res["saved_files"].count("img_nukki.png") == 1

    # https:// URL의 '//'가 보존되는지 검증
    payload = generate_cms_article_payload(
        page.articles[0], page, out_dir, media_url_prefix="https://cdn.myuniv.ac.kr/archive/"
    )
    assert 'src="https://cdn.myuniv.ac.kr/archive/visual_assets/' in payload.content_html
    assert "https:/cdn." not in payload.content_html

    # 번들 generated_at이 경로가 아닌 ISO8601 타임스탬프인지 확인
    bundle_p = export_dataset_cms_bundle(tmp_path)
    bundle_data = json.loads(bundle_p.read_text(encoding="utf-8"))
    assert "T" in bundle_data["generated_at"] and not bundle_data["generated_at"].startswith("C:\\")

    # save_page_text_assets는 표제 변경 시 이전 파일명을 정리하고 기존 이미지 자산은 보존
    page.articles[0].headline = "수정된 표제"
    save_page_text_assets(page, out_dir)
    txt_files = list((out_dir / "articles").glob("*.txt"))
    assert len(txt_files) == 1
    assert "수정된_표제" in txt_files[0].name
    assert (out_dir / "img_nukki.png").exists()

    # 정적 사이트 HTML에 깨진 Google Fonts Pretendard URL이 없고 jsDelivr 분리 로딩 확인
    site_dir = generate_static_archive_website(tmp_path, export_target_dir=tmp_path / "site")
    html_s = (site_dir / "index.html").read_text(encoding="utf-8")
    assert "fonts.googleapis.com/css2?family=Pretendard" not in html_s
    assert "cdn.jsdelivr.net/gh/orioncactus/pretendard" in html_s


def test_auditor_detects_date_mismatch_within_same_issue_number(tmp_path: Path):
    for folder, date_val, pnum in [
        ("p1", "1994-10-18", 1),
        ("p2", "1994-10-19", 2),
    ]:
        d = tmp_path / folder
        d.mkdir()
        meta = {
            "issue_date": date_val,
            "page_num": pnum,
            "issue_number": "201호",
            "masthead": "대학신문",
            "articles": [],
            "visual_assets": [],
        }
        (d / "page_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    reports = audit_archive_issues(tmp_path)
    assert len(reports) == 1
    assert reports[0].has_date_mismatch is True
    assert set(reports[0].date_mismatches) == {"1994-10-18", "1994-10-19"}


def test_multipage_pdf_with_numeric_filename_expands_pages(tmp_path: Path):
    from reportlab.pdfgen import canvas

    pdf_path = tmp_path / "201.pdf"
    c = canvas.Canvas(str(pdf_path))
    c.drawString(100, 700, "Page 1")
    c.showPage()
    c.drawString(100, 700, "Page 2")
    c.showPage()
    c.save()

    db = CheckpointDatabase(tmp_path / "pdf.sqlite")
    added = db.register_files([pdf_path])
    assert added == 2
    tasks = db.get_pending_tasks()
    assert sorted(t.page_num for t in tasks) == [1, 2]


@pytest.mark.anyio
async def test_exaone_page_gate_prevents_queue_wait_from_consuming_page_timeout_and_normalizes_date(
    tmp_path: Path, monkeypatch
):
    in_dir = tmp_path / "input"
    out_dir = tmp_path / "output"
    in_dir.mkdir()
    out_dir.mkdir()

    p1 = in_dir / "1979.05.28(1호)_1면.jpg"
    p2 = in_dir / "1979.07.24(2호)_1면.jpg"
    Image.new("RGB", (400, 500), (245, 245, 240)).save(p1, format="JPEG")
    Image.new("RGB", (400, 500), (240, 240, 235)).save(p2, format="JPEG")

    db = CheckpointDatabase(out_dir / "state.sqlite")
    assert db.register_files([p1, p2]) == 2

    class FakeKoreanDateEngine(GeminiVisionEngine):
        def __init__(self):
            super().__init__(api_key="real-key", model_name="gemini-4-hydrogen", mock_mode=False)
            self.mock_mode = False

        async def analyze_page_async(self, *args, **kwargs):
            hints = kwargs.get("page_hints") or {}
            # 1979-07-24는 VLM이 한국어 날짜 문자열('1979년 7월 24일')을 반환한 경우 시뮬레이션
            raw_date = "1979년 7월 24일" if hints.get("issue_date") == "1979-07-24" else "1979-05-28"
            res = PageLayoutResult(
                issue_date=raw_date,
                page_num=1,
                issue_number="제2호",
                masthead="안동대학보",
                articles=[
                    Article(
                        id="art_01",
                        headline="기사 제목",
                        layout_segments=[LayoutSegment(seq=1, box=Box(ymin=100, xmin=100, ymax=300, xmax=300))],
                        body_text="본교 소식을 전하는 신문 기사 본문이다.",
                    )
                ],
            )
            res._usage = {"prompt_tokens": 100, "output_tokens": 50, "total_tokens": 150}
            return res

    state = {"active": 0, "max_active": 0}

    class SerializingExaoneVerifier:
        model_name = "k-exaone_v2.5"
        provider = "exaone"
        exaone_reasoning_effort = "low"
        custom_system_prompt = None
        exaone_api_key = "test-key"
        mock_mode = False
        last_usage = None

        async def verify_page_articles_batch_async(self, page_result, **kwargs):
            from gp_newspaper_ocr.engine.verifier import ArticleVerificationReport, PageVerificationSummary

            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
            try:
                # 0.16s x 2 = 0.32s > page_timeout(0.25s) 이지만 순번 대기 중에는 타임아웃이 계시되지 않아야 함
                await asyncio.sleep(0.16)
            finally:
                state["active"] -= 1

            art = page_result.articles[0]
            rep = ArticleVerificationReport(
                article_id=art.id,
                original_headline=art.headline,
                verified_headline=art.headline,
                original_body_text=art.body_text,
                verified_body_text=art.body_text,
                has_corrections=False,
                corrections_count=0,
                confidence_score=0.99,
            )
            summary = PageVerificationSummary(
                page_id=f"{page_result.issue_date}_p{page_result.page_num}",
                total_articles=1,
                corrected_articles_count=0,
                total_corrections=0,
                articles_reports=[rep],
                total_usage={"prompt_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            )
            return page_result, summary

        async def aclose(self):
            pass

    orch = BatchOrchestrator(
        db=db,
        engine=FakeKoreanDateEngine(),
        max_workers=2,
        enable_ai_verification=True,
        verifier_model="k-exaone_v2.5",
        reocr_mode="off",
        output_dir=out_dir,
    )
    # 0.25s < 0.32s(총 대기+실행) 이지만 게이트 내부 실행 시간(0.16s)은 0.25s 이내이므로 2건 모두 성공해야 함
    orch.verifier_page_timeout_sec = 0.25
    orch._verifier = SerializingExaoneVerifier()
    monkeypatch.setattr(orch, "_get_verifier", lambda: orch._verifier)

    res = await orch.run_batch(auto_dedup=False, auto_merge_continuity=False, auto_recover_stuck=False)
    assert res["total"] == 2
    assert res["success"] == 2
    assert state["max_active"] == 1
    assert (out_dir / "1979-05-28_p01" / "page_meta.json").exists()
    assert (out_dir / "1979-07-24_p01" / "page_meta.json").exists()
    assert not (out_dir / "1979년_7월_24일_p01").exists()


def test_vlm_cache_key_sensitive_to_thinking_resolution_and_crop_stage2(tmp_path: Path):
    from gp_newspaper_ocr.orchestrator.db import TaskRecord

    db = CheckpointDatabase(tmp_path / "state.sqlite")
    task = TaskRecord(
        task_id="1980.04.14(4호)_2면",
        file_path=str(tmp_path / "2면.jpg"),
        issue_date="1980-04-14",
        page_num=2,
        status="pending",
        retry_count=0,
        error_message=None,
        created_at="2026-11-21T00:00:00+09:00",
        updated_at="2026-11-21T00:00:00+09:00",
        output_dir=None,
        review_notes=None,
        file_hash="abc123def456",
    )

    def _cache_for(**engine_kwargs):
        eng = GeminiVisionEngine(
            api_key="real-key",
            model_name="gemini-4-hydrogen",
            mock_mode=False,
            **engine_kwargs,
        )
        eng.mock_mode = False
        orch = BatchOrchestrator(db=db, engine=eng, output_dir=tmp_path)
        return orch._vlm_cache_file(task, skip_stage2=False)

    base = _cache_for(thinking_level="medium", media_resolution="high", stage2_model="gemini-3.8-flash", crop_stage2=True)
    diff_think = _cache_for(thinking_level="low", media_resolution="high", stage2_model="gemini-3.8-flash", crop_stage2=True)
    diff_res = _cache_for(thinking_level="medium", media_resolution="ultra_high", stage2_model="gemini-3.8-flash", crop_stage2=True)
    diff_s2 = _cache_for(thinking_level="medium", media_resolution="high", stage2_model="gemini-4-hydrogen", crop_stage2=True)
    diff_crop = _cache_for(thinking_level="medium", media_resolution="high", stage2_model="gemini-3.8-flash", crop_stage2=False)

    paths = [base, diff_think, diff_res, diff_s2, diff_crop]
    assert all(p is not None for p in paths)
    assert len({str(p) for p in paths}) == 5
