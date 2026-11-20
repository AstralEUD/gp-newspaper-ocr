import pytest
from PIL import Image
from google.genai import types

from gp_newspaper_ocr.config import Settings, DEFAULT_REOCR_MODEL, DEFAULT_VLM_MODEL, DEFAULT_VERIFIER_MODEL
from gp_newspaper_ocr.engine.gemini_client import (
    ArticleReOCRResult,
    GeminiVisionEngine,
    crop_article_segments,
    identify_suspect_articles,
)
from gp_newspaper_ocr.models.schemas import Article, Box, LayoutSegment, PageLayoutResult


def test_default_models_are_latest_2026(monkeypatch):
    monkeypatch.delenv("DEFAULT_MODEL", raising=False)
    monkeypatch.delenv("VERIFIER_MODEL", raising=False)
    monkeypatch.delenv("REOCR_MODEL", raising=False)
    s = Settings()
    assert DEFAULT_VLM_MODEL == "gemini-4-hydrogen"
    assert DEFAULT_VERIFIER_MODEL == "ollama/gemma4:12b-it-qat"
    assert DEFAULT_REOCR_MODEL == "gemini-3.8-flash"
    assert s.default_model == "gemini-4-hydrogen"
    assert s.verifier_model == "ollama/gemma4:12b-it-qat"
    assert s.reocr_model == "gemini-3.8-flash"


def test_identify_suspect_articles_modes():
    page = PageLayoutResult(
        issue_date="1988-05-15",
        page_num=1,
        articles=[
            # 1. [판독불가] 포함
            Article(
                id="art_unreadable",
                headline="제목1",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=10, xmin=10, ymax=200, xmax=300))],
                body_text="이날 행사에서 [판독불가] 결의문을 낭독하였다.",
            ),
            # 2. 단독 자모 깨짐 (2회 이상)
            Article(
                id="art_jamo",
                headline="제목2",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=10, xmin=310, ymax=200, xmax=600))],
                body_text="학내 ㄱㅏ을 축제가 ㅈㅣ난주 개막했다.",
            ),
            # 3. 반복 루프 환각
            Article(
                id="art_loop",
                headline="제목3",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=210, xmin=10, ymax=400, xmax=300))],
                body_text="학생회는 성명서를 발표했다." * 4,
            ),
            # 4. 면적 대비 텍스트 밀도 이상 (면적 0.04 >= 0.025 인데 본문 < 60자)
            Article(
                id="art_sparse",
                headline="제목4",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=210, xmin=310, ymax=410, xmax=510))],
                body_text="짧은 누락 본문",
            ),
            # 5. 고밀도 세로쓰기 (vertical + >= 150자)
            Article(
                id="art_vertical",
                headline="제목5",
                text_direction="vertical",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=420, xmin=10, ymax=700, xmax=400))],
                body_text="세로쓰기 기사 본문입니다. " * 15,
            ),
            # 6. 정상 가로쓰기 기사 (제외되어야 함)
            Article(
                id="art_clean",
                headline="정상 기사",
                text_direction="horizontal",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=710, xmin=10, ymax=800, xmax=200))],
                body_text="정상적으로 판독된 가로쓰기 단신 기사 본문이며 특이사항이 전혀 없는 기사입니다.",
            ),
        ],
    )

    assert identify_suspect_articles(page, mode="off") == []

    all_suspects = identify_suspect_articles(page, mode="all")
    assert len(all_suspects) == 6

    adaptive_suspects = identify_suspect_articles(page, mode="adaptive")
    adaptive_ids = [a.id for _, a, _ in adaptive_suspects]
    assert "art_unreadable" in adaptive_ids
    assert "art_jamo" in adaptive_ids
    assert "art_loop" in adaptive_ids
    assert "art_sparse" in adaptive_ids
    assert "art_vertical" in adaptive_ids
    assert "art_clean" not in adaptive_ids


def test_crop_article_segments_order():
    img = Image.new("RGB", (1000, 1000), color=(255, 255, 255))
    art = Article(
        id="art_l",
        headline="L자형 기사",
        layout_segments=[
            LayoutSegment(seq=2, box=Box(ymin=400, xmin=100, ymax=600, xmax=800)),  # 700x200 (+padding)
            LayoutSegment(seq=1, box=Box(ymin=100, xmin=500, ymax=350, xmax=800)),  # 300x250 (+padding)
        ],
        body_text="본문",
    )
    crops = crop_article_segments(img, art, padding_ratio=0.0)
    assert len(crops) == 2
    # seq=1 먼저 (너비 300), seq=2 나중 (너비 700)
    assert crops[0].size == (300, 250)
    assert crops[1].size == (700, 200)


def test_gemini_4_thinking_and_media_resolution_config():
    # 1. Gemini 4 Hydrogen: xhigh 허용 및 per-part ultra_high 지원
    engine_h = GeminiVisionEngine(
        api_key="MOCK",
        model_name="gemini-4-hydrogen",
        thinking_level="xhigh",
        media_resolution="ultra_high",
    )
    cfg_h = engine_h._build_generate_config("sys", PageLayoutResult)
    assert cfg_h.thinking_config is not None
    assert cfg_h.thinking_config.thinking_level == types.ThinkingLevel.XHIGH

    part_h = engine_h._build_image_part(Image.new("RGB", (100, 100)))
    assert part_h.media_resolution is not None
    assert part_h.media_resolution.level == types.PartMediaResolutionLevel.MEDIA_RESOLUTION_ULTRA_HIGH

    # 2. Gemini 4 Argon: xhigh -> high 자동 클램핑
    engine_a = GeminiVisionEngine(
        api_key="MOCK",
        model_name="gemini-4-argon",
        thinking_level="xhigh",
        media_resolution="high",
    )
    cfg_a = engine_a._build_generate_config("sys", PageLayoutResult)
    assert cfg_a.thinking_config is not None
    assert cfg_a.thinking_config.thinking_level == types.ThinkingLevel.HIGH


@pytest.mark.anyio
async def test_refine_page_articles_async_with_guardrail(monkeypatch):
    engine = GeminiVisionEngine(api_key="dummy-real-key", model_name="gemini-4-hydrogen")
    engine.mock_mode = False

    long_orig = ("본래 충분히 길게 추출된 1차 세로쓰기 기사 본문 텍스트입니다. " * 5).strip()  # ~178자
    page = PageLayoutResult(
        issue_date="1988-05-15",
        page_num=1,
        articles=[
            Article(
                id="art_fix",
                headline="개선 대상 기사",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=100, xmin=100, ymax=300, xmax=400))],
                body_text="이날 [판독불가] 행사가 열렸다.",
            ),
            Article(
                id="art_guard_drop",
                headline="보호 대상 기사",
                text_direction="vertical",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=350, xmin=100, ymax=700, xmax=400))],
                body_text=long_orig,
            ),
        ],
    )

    async def fake_reocr(image_input, article, page_context="", reason=""):
        if article.id == "art_fix":
            res = ArticleReOCRResult(
                headline="개선된 표제",
                body_text="이날 학술심포지엄 행사가 성황리에 열렸다.",
            )
            updated, _ = engine._apply_reocr_guardrail(article, res)
            return updated, {"prompt_tokens": 200, "output_tokens": 50, "total_tokens": 250}
        # 크롭 실패로 50% 미만 본문이 반환된 경우 -> 가드레일로 1차 원문 보존
        res_bad = ArticleReOCRResult(headline="잘린 표제", body_text="짧은 잘린 본문")
        updated, _ = engine._apply_reocr_guardrail(article, res_bad)
        return updated, {"prompt_tokens": 200, "output_tokens": 20, "total_tokens": 220}

    monkeypatch.setattr(engine, "reocr_article_crop_async", fake_reocr)

    img = Image.new("RGB", (1000, 1400), color=(255, 255, 255))
    refined_page, stats = await engine.refine_page_articles_async(img, page, mode="adaptive")

    assert stats["suspect_count"] == 2
    assert stats["refined_count"] == 1
    assert stats["usage"]["total_tokens"] == 470
    assert refined_page.articles[0].body_text == "이날 학술심포지엄 행사가 성황리에 열렸다."
    assert refined_page.articles[1].body_text == long_orig.strip()


def test_json_repair_tiled_remap_hints_and_clipped_suspect():
    from gp_newspaper_ocr.engine.gemini_client import (
        _attempt_json_repair,
        _build_hint_block,
        _merge_tiled_strip_results,
        _remap_strip_result,
    )
    from gp_newspaper_ocr.models.schemas import ImageAsset

    # 1. 절단된 JSON 부분 복구 검증
    truncated = (
        '{"issue_date": "1988-05-15", "page_num": 1, "articles": ['
        '{"id": "art_01", "headline": "첫 기사", "body_text": "정상 전사된 첫 번째 기사 본문입니다."},'
        '{"id": "art_02", "headline": "잘린'
    )
    repaired = _attempt_json_repair(truncated)
    assert repaired is not None
    assert len(repaired["articles"]) == 1
    assert repaired["articles"][0]["headline"] == "첫 기사"

    # 2. 상·하 2분할 스트립 좌표 재매핑 및 중복 병합 검증
    top_strip = PageLayoutResult(
        issue_date="1988-05-15",
        page_num=1,
        articles=[
            Article(
                id="art_1",
                headline="상단 기사",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=100, xmin=50, ymax=500, xmax=900))],
                body_text="상단 기사 내용",
                attached_image_ids=["img_1"],
            )
        ],
        visual_assets=[
            ImageAsset(id="img_1", box=Box(ymin=200, xmin=100, ymax=400, xmax=400), caption="상단 사진")
        ],
    )
    bot_strip = PageLayoutResult(
        issue_date="1988-05-15",
        page_num=1,
        articles=[
            Article(
                id="art_1",
                headline="하단 기사",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=500, xmin=50, ymax=900, xmax=900))],
                body_text="하단 기사 내용",
            )
        ],
    )
    merged = _merge_tiled_strip_results(
        _remap_strip_result(top_strip, 0.0, 0.54),
        _remap_strip_result(bot_strip, 0.46, 1.0),
    )
    assert len(merged.articles) == 2
    assert merged.articles[0].layout_segments[0].box.ymin == 54.0
    assert merged.articles[1].layout_segments[0].box.ymin > 700.0
    assert merged.articles[0].attached_image_ids == ["img_01"]

    # 3. 힌트 블록 및 과소/클리핑 박스 탐지 검증
    hint_s = _build_hint_block({"issue_date": "1988-05-15", "page_num": 3}, "디지털 원문 발췌")
    assert "1988-05-15" in hint_s
    assert "디지털 원문 발췌" in hint_s

    clip_page = PageLayoutResult(
        articles=[
            Article(
                id="art_clip",
                headline="클리핑 의심 기사",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=100, xmin=100, ymax=125, xmax=200))],  # area=0.0025 < 0.004
                body_text="매우 긴 본문인데 세그먼트 박스가 지나치게 작게 잘린 경우를 점검합니다. " * 3,
            )
        ]
    )
    clip_suspects = identify_suspect_articles(clip_page, mode="adaptive")
    assert len(clip_suspects) == 1
    assert "잘림 의심" in clip_suspects[0][2]


def test_two_stage_geometry_merge_and_ad_filtering():
    from gp_newspaper_ocr.engine.gemini_client import (
        GroundedArticleBox,
        GroundedSegmentBox,
        GroundedStandaloneBox,
        GroundedVisualItem,
        Stage1LayoutBoxes,
        Stage1VisualBoxes,
        Stage2ArticleText,
        Stage2PageTranscription,
        _merge_stage1_and_stage2,
    )

    s1_layout = Stage1LayoutBoxes(
        issue_date="1979-05-28",
        page_num=4,
        masthead="안동대학보",
        articles=[
            GroundedArticleBox(
                id="art_01",
                headline="이론보다 실천을",
                text_direction="vertical",
                segments=[GroundedSegmentBox(seq=1, box_2d=[100, 50, 500, 480])],
            ),
            GroundedArticleBox(
                id="art_02",
                headline="봄의 문턱에 서서",
                text_direction="vertical",
                segments=[GroundedSegmentBox(seq=1, box_2d=[100, 500, 500, 950])],
            ),
        ],
        standalone_contents=[
            GroundedStandaloneBox(id="masthead", content_type="masthead", box_2d=[20, 40, 90, 960]),
            GroundedStandaloneBox(id="ad_01", content_type="advertisement", box_2d=[750, 50, 960, 950]),
        ],
    )
    s1_visuals = Stage1VisualBoxes(
        items=[
            GroundedVisualItem(box_2d=[180, 70, 320, 200], asset_type="photo", description="인물 사진"),
            # 중복 박스 (IoU >= 0.65 -> 제거)
            GroundedVisualItem(box_2d=[182, 72, 318, 198], asset_type="other", description="중복"),
            GroundedVisualItem(box_2d=[200, 520, 290, 650], asset_type="illustration", description="펜화 삽화"),
            # 하단 상업 광고 내부 그림 -> 필터링되어야 함
            GroundedVisualItem(box_2d=[780, 100, 900, 250], asset_type="illustration", description="광고 그림"),
        ]
    )
    s2_text = Stage2PageTranscription(
        articles=[
            Stage2ArticleText(id="art_01", headline="이론보다 실천을", text_direction="vertical", body_text="첫 기사 원문"),
            Stage2ArticleText(id="art_02", headline="봄의 문턱에 서서", text_direction="vertical", body_text="둘째 기사 원문"),
            Stage2ArticleText(id="art_90", headline="추가 단신", text_direction="horizontal", body_text="누락 보완 기사"),
        ]
    )

    merged = _merge_stage1_and_stage2(s1_layout, s1_visuals, s2_text)
    assert merged.issue_date == "1979-05-28"
    assert len(merged.visual_assets) == 2
    assert [v.id for v in merged.visual_assets] == ["img_01", "img_02"]
    assert merged.articles[0].attached_image_ids == ["img_01"]
    assert merged.articles[1].attached_image_ids == ["img_02"]
    assert merged.articles[0].layout_segments[0].box.ymin == 100.0
    assert len(merged.articles) == 3


@pytest.mark.anyio
async def test_two_stage_analyze_page_async_usage_and_fallback(monkeypatch):
    from types import SimpleNamespace
    from gp_newspaper_ocr.engine.gemini_client import (
        GroundedArticleBox,
        GroundedSegmentBox,
        GroundedVisualItem,
        Stage1LayoutBoxes,
        Stage1VisualBoxes,
        Stage2ArticleText,
        Stage2PageTranscription,
    )

    engine = GeminiVisionEngine(
        api_key="dummy-key",
        model_name="gemini-4-hydrogen",
        two_stage_grounding=True,
        visual_grounding_model="gemini-3.8-flash",
    )
    engine.mock_mode = False
    monkeypatch.setattr(engine, "_ensure_client", lambda: object())

    seen_calls = []

    async def fake_call_async(**kwargs):
        schema = kwargs["response_schema"]
        seen_calls.append((kwargs.get("model_override") or engine.model_name, schema.__name__))
        if schema is Stage1LayoutBoxes:
            payload = Stage1LayoutBoxes(
                issue_date="1979-05-28",
                page_num=4,
                articles=[
                    GroundedArticleBox(
                        id="art_01",
                        headline="표제1",
                        segments=[GroundedSegmentBox(seq=1, box_2d=[100, 100, 400, 450])],
                    )
                ],
            ).model_dump_json()
            meta = SimpleNamespace(prompt_token_count=100, candidates_token_count=40, thoughts_token_count=10, total_token_count=150)
            return SimpleNamespace(text=payload, usage_metadata=meta)
        if schema is Stage1VisualBoxes:
            payload = Stage1VisualBoxes(
                items=[GroundedVisualItem(box_2d=[150, 120, 260, 220], asset_type="photo", description="사진")]
            ).model_dump_json()
            meta = SimpleNamespace(prompt_token_count=80, candidates_token_count=20, thoughts_token_count=0, total_token_count=100)
            return SimpleNamespace(text=payload, usage_metadata=meta)
        payload = Stage2PageTranscription(
            articles=[Stage2ArticleText(id="art_01", headline="표제1", body_text="복원된 원문 본문")]
        ).model_dump_json()
        meta = SimpleNamespace(prompt_token_count=200, candidates_token_count=100, thoughts_token_count=20, total_token_count=320)
        return SimpleNamespace(text=payload, usage_metadata=meta)

    monkeypatch.setattr(engine, "_call_generate_async", fake_call_async)
    res = await engine.analyze_page_async(Image.new("RGB", (800, 1200), (255, 255, 255)))
    assert len(res.articles) == 1
    assert res.articles[0].attached_image_ids == ["img_01"]
    assert res.visual_assets[0].asset_type == "photo"
    assert res._usage["prompt_tokens"] == 380
    assert res._usage["output_tokens"] == 190  # 50 + 20 + 120
    assert ("gemini-3.8-flash", "Stage1VisualBoxes") in seen_calls

    # Stage 1A 0건 반환 시 단일 호출 폴백 검증
    async def fake_call_fallback(**kwargs):
        schema = kwargs["response_schema"]
        if schema is Stage1LayoutBoxes:
            meta = SimpleNamespace(prompt_token_count=50, candidates_token_count=10, thoughts_token_count=0, total_token_count=60)
            return SimpleNamespace(text=Stage1LayoutBoxes(articles=[]).model_dump_json(), usage_metadata=meta)
        if schema is Stage1VisualBoxes:
            meta = SimpleNamespace(prompt_token_count=40, candidates_token_count=10, thoughts_token_count=0, total_token_count=50)
            return SimpleNamespace(text=Stage1VisualBoxes().model_dump_json(), usage_metadata=meta)
        fallback_page = PageLayoutResult(
            issue_date="1979-05-28",
            page_num=4,
            articles=[Article(id="art_fb", headline="폴백 기사", body_text="폴백 본문")],
        ).model_dump_json()
        meta = SimpleNamespace(prompt_token_count=300, candidates_token_count=100, thoughts_token_count=0, total_token_count=400)
        return SimpleNamespace(text=fallback_page, usage_metadata=meta)

    monkeypatch.setattr(engine, "_call_generate_async", fake_call_fallback)
    fb_res = await engine.analyze_page_async(Image.new("RGB", (800, 1200), (255, 255, 255)))
    assert fb_res.articles[0].id == "art_fb"
    assert fb_res._usage["prompt_tokens"] == 350


def test_reocr_guardrail_tightened_for_clean_long_article():
    engine = GeminiVisionEngine(api_key="MOCK")
    clean_orig = (
        "안동대학 개교 기념 학술 심포지엄이 본관 대강당에서 성황리에 개최되었으며, "
        "전국 주요 대학 학장단과 교수 및 재학생 일동이 참석하여 교육 과정 개편 방안을 "
        "진지하게 논의하고 대학 언론의 새로운 사명을 다짐하였다. 행사 이후 기념 촬영이 이어졌다."
    )  # 135자 비반복 정상 본문
    art_clean = Article(id="art_clean", headline="정상", body_text=clean_orig)
    partial_reocr = ArticleReOCRResult(headline="정상", body_text=clean_orig[:85])  # ~63% (<72%)
    _, accepted_clean = engine._apply_reocr_guardrail(art_clean, partial_reocr)
    assert accepted_clean is False

    corrupt_orig = clean_orig + " [판독불가] 구간 포함."
    art_corrupt = Article(id="art_bad", headline="훼손", body_text=corrupt_orig)
    reocr_recovered = ArticleReOCRResult(headline="훼손", body_text=clean_orig[:80])  # >=50% 허용
    _, accepted_corrupt = engine._apply_reocr_guardrail(art_corrupt, reocr_recovered)
    assert accepted_corrupt is True


def test_refined_reocr_selection_permanent_error_boundary_and_stage1b_polygon():
    from types import SimpleNamespace
    from gp_newspaper_ocr.engine.gemini_client import (
        GroundedArticleBox,
        GroundedSegmentBox,
        GroundedVisualItem,
        Stage1LayoutBoxes,
        Stage1VisualBoxes,
        Stage2ArticleText,
        Stage2PageTranscription,
        _merge_stage1_and_stage2,
        is_permanent_api_error,
    )

    # 1. 고밀도 정상 세로쓰기 기사는 adaptive 모드에서 재독해 제외, 다단(>=2)/저밀도/defect_only 구분 검증
    dense_vert = Article(
        id="art_dense_vert",
        headline="고밀도 세로 기사",
        text_direction="vertical",
        layout_segments=[LayoutSegment(seq=1, box=Box(ymin=100, xmin=100, ymax=300, xmax=300))],  # area=0.04, thresh=112
        body_text=(
            "경상대학보 제100호 발행을 기념하여 총장 축하사가 실렸으며 "
            "캠퍼스 내 도서관 신축 공사와 학술 세미나 일정이 상세히 안내되었다. "
            "학생회 임원진 선거 결과와 동아리 연합회 활동 보고도 함께 수록되었으며 "
            "동문회 기금 모금 약정 및 신임 교수 연구실 배정 공고와 교내 체육대회 대진표도 지면 하단에 실렸다."
        ),
    )
    multi_seg_vert = Article(
        id="art_l_vert",
        headline="다단 세로 기사",
        text_direction="vertical",
        layout_segments=[
            LayoutSegment(seq=1, box=Box(ymin=100, xmin=100, ymax=200, xmax=300)),
            LayoutSegment(seq=2, box=Box(ymin=200, xmin=100, ymax=300, xmax=400)),
        ],
        body_text=(
            "L자형 다단 배치로 나뉜 세로쓰기 기사는 영역 경계에서 행 순서가 뒤섞이기 쉽다. "
            "농업생명과학대학 실습 농장 확장 사업과 장학금 수여식 소식을 전하는 장문의 본문으로 "
            "각 단락마다 다양한 학사 일정과 교수진 인사 이동 내역이 빠짐없이 정리되어 실렸으며 "
            "교내 문학상 당선작 전문과 심사평까지 두 개 이상의 분할 세그먼트에 걸쳐 상세히 게재되었다."
        ),
    )
    broken_art = Article(
        id="art_defect",
        headline="결함 기사",
        text_direction="horizontal",
        layout_segments=[LayoutSegment(seq=1, box=Box(ymin=400, xmin=100, ymax=500, xmax=400))],
        body_text="판독 불가 문자 ■■■ 포함 본문입니다.",
    )
    page = PageLayoutResult(articles=[dense_vert, multi_seg_vert])
    assert [a.id for _, a, _ in identify_suspect_articles(page, mode="adaptive")] == []
    assert identify_suspect_articles(page, mode="defect_only") == []
    assert [a.id for _, a, _ in identify_suspect_articles(PageLayoutResult(articles=[dense_vert, broken_art]), mode="defect_only")] == ["art_defect"]

    # 2. 숫자 '14040'에 '404' 부분일치 오탐 방지
    assert is_permanent_api_error(RuntimeError("Resource exhausted: total_tokens=14040")) is False
    assert is_permanent_api_error(RuntimeError("404 NOT_FOUND: model missing")) is True

    # 3. Stage-1B 다각형 누끼 좌표 보존 & Stage-2 절단 JSON 복구
    s1_l = Stage1LayoutBoxes(
        articles=[GroundedArticleBox(id="art_01", headline="제목", segments=[GroundedSegmentBox(seq=1, box_2d=[100, 100, 400, 400])])]
    )
    s1_v = Stage1VisualBoxes(
        items=[
            GroundedVisualItem(
                box_2d=[150, 150, 250, 250],
                asset_type="illustration",
                shape_type="irregular",
                polygon=[[160, 160], [240, 160], [200, 240]],
                description="꽃 삽화",
            )
        ]
    )
    s2 = Stage2PageTranscription(articles=[Stage2ArticleText(id="art_01", headline="제목", body_text="본문")])
    merged = _merge_stage1_and_stage2(s1_l, s1_v, s2)
    assert merged.visual_assets[0].shape_type == "irregular"
    assert merged.visual_assets[0].polygon is not None and len(merged.visual_assets[0].polygon) == 3

    engine = GeminiVisionEngine(api_key="MOCK")
    trunc_s2 = '{"articles": [{"id": "art_01", "headline": "복구제목", "body_text": "복구본문"}, {"id": "art_02", "head'
    parsed_s2, _ = engine._parse_schema_response(SimpleNamespace(text=trunc_s2, usage_metadata=None), Stage2PageTranscription)
    assert len(parsed_s2.articles) == 1
    assert parsed_s2.articles[0].headline == "복구제목"


@pytest.mark.anyio
async def test_reocr_uses_dedicated_reocr_model_override(monkeypatch):
    from types import SimpleNamespace

    captured_models = []
    engine = GeminiVisionEngine(
        api_key="fake-key",
        model_name="gemini-4-hydrogen",
        reocr_model="gemini-3.8-flash",
    )
    engine.mock_mode = False

    async def fake_reocr_call(**kwargs):
        captured_models.append(kwargs.get("model_override"))
        meta = SimpleNamespace(prompt_token_count=100, candidates_token_count=40, thoughts_token_count=0, total_token_count=140)
        return SimpleNamespace(
            text=ArticleReOCRResult(
                headline="제목",
                body_text="복원된 본문 전체 텍스트가 정상적으로 전사되어 충분한 길이를 확보했습니다.",
            ).model_dump_json(),
            usage_metadata=meta,
        )

    monkeypatch.setattr(engine, "_call_generate_async", fake_reocr_call)
    art = Article(
        id="art_01",
        headline="제목",
        layout_segments=[LayoutSegment(seq=1, box=Box(ymin=10, xmin=10, ymax=300, xmax=300))],
        body_text="[판독불가] 구간이 포함된 1차 초안 텍스트입니다. 길이를 맞추기 위한 문장입니다.",
    )
    page = PageLayoutResult(issue_date="1980-01-01", page_num=1, articles=[art])
    refined_page, stats = await engine.refine_page_articles_async(
        Image.new("RGB", (500, 500), (255, 255, 255)),
        page,
        mode="defect_only",
    )
    assert captured_models == ["gemini-3.8-flash"]
    assert stats["refined_count"] == 1
    assert "복원된 본문" in refined_page.articles[0].body_text


def test_caption_stage2_priority_reconciliation_and_corrupt_image_error():
    from PIL import UnidentifiedImageError
    from gp_newspaper_ocr.engine.gemini_client import (
        GroundedArticleBox,
        GroundedSegmentBox,
        GroundedVisualItem,
        Stage1LayoutBoxes,
        Stage1VisualBoxes,
        Stage2ArticleText,
        Stage2PageTranscription,
        Stage2VisualCaption,
        _merge_stage1_and_stage2,
        is_permanent_api_error,
    )

    assert is_permanent_api_error(UnidentifiedImageError("cannot identify AppleDouble")) is True

    s1_l = Stage1LayoutBoxes(
        articles=[
            GroundedArticleBox(
                id="art_01",
                headline="개교 기념식 성황",
                attached_image_ids=["img_01", "img_02"],
                segments=[GroundedSegmentBox(seq=1, box_2d=[100, 100, 500, 500])],
            )
        ]
    )
    s1_v = Stage1VisualBoxes(
        items=[
            GroundedVisualItem(
                box_2d=[120, 120, 260, 260],
                asset_type="photo",
                shape_type="rectangle",
                caption="1차 초안 오독 캡션",
                description="Black and white photo of anniversary ceremony",
            ),
            GroundedVisualItem(
                box_2d=[300, 120, 420, 260],
                asset_type="photo",
                shape_type="rectangle",
                caption=None,
                description="축사 모습",
            ),
        ]
    )
    s2 = Stage2PageTranscription(
        articles=[
            Stage2ArticleText(
                id="art_01",
                headline="개교 기념식 성황",
                body_text=(
                    "안동대학 개교 기념식이 교정에서 열렸다.\n"
                    "<사진: ◀ 기념식에서 축사하는 총장>\n"
                    "<사진설명: 신입생 환영 행사 장면>\n"
                    "이날 행사에는 교수와 학생 300여 명이 참석했다."
                ),
            )
        ],
        visual_captions=[
            Stage2VisualCaption(
                id="img_01",
                caption="◀ 기념식에서 축사하는 총장",
                description_ko="연단에서 축사 중인 대학 총장의 흑백 사진",
            )
        ],
    )
    merged = _merge_stage1_and_stage2(s1_l, s1_v, s2)
    assert merged.visual_assets[0].caption == "◀ 기념식에서 축사하는 총장"
    assert merged.visual_assets[0].context_text == "연단에서 축사 중인 대학 총장의 흑백 사진"
    # img_02의 빈 캡션은 본문 <사진설명: ...>에서 자동 복원되고 본문에서는 중복 캡션이 분리되어야 함
    assert merged.visual_assets[1].caption == "신입생 환영 행사 장면"
    cleaned_body = merged.articles[0].body_text
    assert "<사진:" not in cleaned_body
    assert "<사진설명:" not in cleaned_body
    assert "안동대학 개교 기념식이 교정에서 열렸다." in cleaned_body
    assert "교수와 학생 300여 명이 참석했다." in cleaned_body


def test_gemini_client_service_tier_flex_config():
    from google.genai import types
    from gp_newspaper_ocr.engine.gemini_client import GeminiVisionEngine
    from pydantic import BaseModel

    class DummySchema(BaseModel):
        msg: str

    engine_flex = GeminiVisionEngine(mock_mode=True, service_tier="flex")
    assert engine_flex.service_tier == "flex"
    cfg_flex = engine_flex._build_generate_config(
        system_instruction="sys",
        response_schema=DummySchema,
    )
    assert getattr(cfg_flex, "service_tier", None) == types.ServiceTier.FLEX

    # strip_advanced=True일 때는 기본 설정으로 생성
    cfg_stripped = engine_flex._build_generate_config(
        system_instruction="sys",
        response_schema=DummySchema,
        strip_advanced=True,
    )
    assert getattr(cfg_stripped, "service_tier", None) is None

    # standard일 때는 service_tier 지정 안 함
    engine_std = GeminiVisionEngine(mock_mode=True, service_tier="standard")
    cfg_std = engine_std._build_generate_config(
        system_instruction="sys",
        response_schema=DummySchema,
    )
    assert getattr(cfg_std, "service_tier", None) is None


@pytest.mark.anyio
async def test_unified_stage1_orthogonal_grounding_and_pdf_flash_routing(monkeypatch):
    from types import SimpleNamespace
    from gp_newspaper_ocr.engine.gemini_client import (
        GroundedArticleBox,
        GroundedSegmentBox,
        GroundedStandaloneBox,
        GroundedVisualItem,
        Stage1LayoutBoxes,
        Stage1VisualBoxes,
        Stage2ArticleText,
        Stage2PageTranscription,
        _merge_stage1_and_stage2,
    )

    # 1. Stage-1 통합 visual_assets가 기사 본문 한가운데 찍힌 Stage-1B 가짜 사진 박스를 차단하고,
    #    중복 masthead를 정규화하며, 사진 가장자리를 침범한 기사 세그먼트를 스냅하는지 검증
    s1_layout = Stage1LayoutBoxes(
        issue_date="1979-07-24",
        page_num=1,
        masthead="安東大學報",
        articles=[
            GroundedArticleBox(
                id="art_01",
                headline="대학교육 세미나",
                segments=[
                    # 좌측 상단 사진(img_01: xmin=48..401, ymin=100..203)의 우측 절반을 침범한 세그먼트(xmin=189..560)
                    GroundedSegmentBox(seq=1, box_2d=[95, 189, 210, 560]),
                ],
            ),
            GroundedArticleBox(
                id="art_02",
                headline="보육과 교육실습",
                segments=[
                    GroundedSegmentBox(seq=1, box_2d=[480, 480, 620, 660]),
                ],
            ),
        ],
        visual_assets=[
            GroundedVisualItem(
                box_2d=[100, 48, 203, 401],
                asset_type="photo",
                description="농촌 봉사활동 사진",
            ),
        ],
        standalone_contents=[
            GroundedStandaloneBox(id="masthead_01", content_type="masthead", box_2d=[54, 45, 80, 955]),
            GroundedStandaloneBox(id="masthead_02", content_type="masthead", box_2d=[82, 886, 250, 955]),
        ],
    )
    # Stage-1B가 art_02 텍스트 한가운데([490, 500, 600, 640])에 오탐한 가짜 사진 박스
    s1_vis_hallucinated = Stage1VisualBoxes(
        items=[
            GroundedVisualItem(
                box_2d=[490, 500, 600, 640],
                asset_type="photo",
                description="텍스트 위 오탐 박스",
            ),
        ]
    )
    s2_text = Stage2PageTranscription(
        articles=[
            Stage2ArticleText(id="art_01", headline="대학교육 세미나", body_text="세미나 본문"),
            Stage2ArticleText(id="art_02", headline="보육과 교육실습", body_text="보육과 실습 본문"),
        ]
    )
    merged = _merge_stage1_and_stage2(s1_layout, s1_vis_hallucinated, s2_text)
    # 텍스트 위 오탐 사진 박스가 차단되어 실제 사진 1건만 남아야 함
    assert len(merged.visual_assets) == 1
    assert merged.visual_assets[0].box.xmin == 48.0
    # 사진 우측(xmax=401)을 침범했던 art_01 세그먼트의 xmin이 401.0으로 깔끔히 스냅되어야 함
    assert merged.articles[0].layout_segments[0].box.xmin == 401.0
    # 중복 masthead 2건 중 세로 메인 제호 1건만 masthead로 남고 상단 얇은 헤더 바는 other로 정규화되어야 함
    mh_list = [sc for sc in merged.standalone_contents if sc.content_type == "masthead"]
    assert len(mh_list) == 1
    assert mh_list[0].id == "masthead_02"

    # 2. 일반 이미지(Stage1: Hydrogen, Stage2: Flash) vs PDF 기반 페이지(Stage1 & Stage2: Flash 자동 라우팅) 검증
    engine = GeminiVisionEngine(
        api_key="dummy-key",
        model_name="gemini-4-hydrogen",
        two_stage_grounding=True,
        stage2_model="gemini-3.8-flash",
        pdf_routing_model="gemini-3.8-flash",
        auto_route_pdf_to_flash=True,
    )
    engine.mock_mode = False
    monkeypatch.setattr(engine, "_ensure_client", lambda: object())

    call_log = []

    async def fake_gen_async(**kwargs):
        schema = kwargs["response_schema"]
        m_used = kwargs.get("model_override") or engine.model_name
        t_used = kwargs.get("thinking_level_override")
        call_log.append((schema.__name__, m_used, t_used))
        meta = SimpleNamespace(prompt_token_count=100, candidates_token_count=50, thoughts_token_count=0, total_token_count=150)
        if schema is Stage1LayoutBoxes:
            return SimpleNamespace(
                text=Stage1LayoutBoxes(
                    articles=[GroundedArticleBox(id="art_01", headline="제목", segments=[GroundedSegmentBox(seq=1, box_2d=[100, 100, 300, 300])])]
                ).model_dump_json(),
                usage_metadata=meta,
            )
        if schema is Stage1VisualBoxes:
            return SimpleNamespace(text=Stage1VisualBoxes(items=[]).model_dump_json(), usage_metadata=meta)
        return SimpleNamespace(
            text=Stage2PageTranscription(
                articles=[Stage2ArticleText(id="art_01", headline="제목", body_text="본문")]
            ).model_dump_json(),
            usage_metadata=meta,
        )

    monkeypatch.setattr(engine, "_call_generate_async", fake_gen_async)

    # 일반 스캔 이미지 호출: Stage1LayoutBoxes는 gemini-4-hydrogen, Stage2PageTranscription은 gemini-3.8-flash
    call_log.clear()
    await engine.analyze_page_async(Image.new("RGB", (600, 800), (255, 255, 255)), is_pdf_source=False)
    s1_calls = [m for name, m, _ in call_log if name == "Stage1LayoutBoxes"]
    s2_calls = [m for name, m, _ in call_log if name == "Stage2PageTranscription"]
    s1b_thinking = [t for name, _, t in call_log if name == "Stage1VisualBoxes"]
    assert s1_calls == ["gemini-4-hydrogen"]
    assert s2_calls == ["gemini-3.8-flash"]
    # Stage-1B는 좌표 검출 전용 경량 단계이므로 thinking='off'로 동작
    assert s1b_thinking == ["off"]

    # PDF 기반 페이지 호출: Stage1LayoutBoxes와 Stage2PageTranscription 모두 gemini-3.8-flash로 자동 라우팅
    call_log.clear()
    await engine.analyze_page_async(Image.new("RGB", (600, 800), (255, 255, 255)), is_pdf_source=True)
    s1_pdf_calls = [m for name, m, _ in call_log if name == "Stage1LayoutBoxes"]
    s2_pdf_calls = [m for name, m, _ in call_log if name == "Stage2PageTranscription"]
    assert s1_pdf_calls == ["gemini-3.8-flash"]
    assert s2_pdf_calls == ["gemini-3.8-flash"]


def test_crop_merge_vertical_and_year_routing():
    img = Image.new("RGB", (1000, 1000), color=(255, 255, 255))
    art = Article(
        id="art_l",
        headline="L자형 기사",
        layout_segments=[
            LayoutSegment(seq=1, box=Box(ymin=100, xmin=500, ymax=350, xmax=800)),
            LayoutSegment(seq=2, box=Box(ymin=400, xmin=100, ymax=600, xmax=800)),
        ],
        body_text="본문",
    )
    merged = crop_article_segments(img, art, padding_ratio=0.0, max_dimension=2048, merge_vertical=True)
    assert len(merged) == 1
    assert merged[0].size == (700, 466)  # width=max(300,700), height=250+16+200

    engine = GeminiVisionEngine(api_key="dummy-key", model_name="gemini-4-hydrogen", pdf_routing_model="gemini-3.8-flash")
    s1_old, _, _ = engine._resolve_page_models(is_pdf_source=False, issue_date="1985-05-01")
    s1_new, s2_new, routed = engine._resolve_page_models(is_pdf_source=False, issue_date="1995-05-01")
    assert s1_old == "gemini-4-hydrogen"
    assert routed is True and s1_new == "gemini-3.8-flash" and s2_new == "gemini-3.8-flash"


def test_reocr_patch_for_long_article():
    from gp_newspaper_ocr.engine.gemini_client import ArticleReOCRPatchItem, ArticleReOCRPatchResult

    long_body = ("학생회 정기 총회가 본관 대강당에서 열렸다. " * 12) + "이날 대합의 발전 방향을 논의했다."
    art = Article(id="art_long", headline="총회", body_text=long_body)
    assert GeminiVisionEngine._should_use_reocr_patch(art) is True
    patch = ArticleReOCRPatchResult(
        corrections=[ArticleReOCRPatchItem(original_snippet="대합의 발전", corrected_snippet="대학의 발전")]
    )
    updated = GeminiVisionEngine._apply_reocr_patch_result(art, patch)
    assert "대학의 발전 방향" in updated.body_text
    assert len(updated.body_text) == len(long_body)




