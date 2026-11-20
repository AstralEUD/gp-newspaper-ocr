import pytest
from pathlib import Path
from gp_newspaper_ocr.models.schemas import (
    Box,
    LayoutSegment,
    Article,
    PageLayoutResult,
)
from gp_newspaper_ocr.search.search_engine import ArticleSearchEngine


def test_fts5_article_search(tmp_path: Path):
    db_path = tmp_path / "test_search.sqlite"
    engine = ArticleSearchEngine(db_path)

    page = PageLayoutResult(
        issue_date="1987-06-10",
        page_num=1,
        issue_number="제140호",
        masthead="大學新聞",
        articles=[
            Article(
                id="art_01",
                headline="6월 민주항쟁 기념 특별 학술제",
                subtitle="민주주의 발전과 학원의 역할",
                byline="이민수 기자",
                category="보도",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=100, xmin=100, ymax=400, xmax=500))],
                body_text="오늘 본교 캠퍼스에서 6월 민주항쟁을 기념하는 대규모 학술 심포지엄이 개최되었다.",
            ),
            Article(
                id="art_02",
                headline="총학생회 선거 일정 공고",
                subtitle="입후보자 등록 개시",
                byline="선거관리위원회",
                category="공고",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=500, xmin=100, ymax=800, xmax=500))],
                body_text="제25대 총학생회장 선출을 위한 입후보자 등록이 시작되었다.",
            ),
        ],
    )

    out_dir = tmp_path / "1987-06-10_p01"
    cnt = engine.index_page_articles(page, out_dir)
    assert cnt == 2

    # 1. '민주항쟁' 키워드 검색
    results = engine.search("민주항쟁")
    assert len(results) >= 1
    assert results[0]["headline"] == "6월 민주항쟁 기념 특별 학술제"
    assert "<mark" in results[0]["highlight_snippet"]

    # 2. '총학생회' 키워드 검색
    results_stu = engine.search("총학생회")
    assert len(results_stu) >= 1
    assert "선거" in results_stu[0]["headline"]

    # 3. 카테고리 필터 검색
    results_filter = engine.search("등록", category="공고")
    assert len(results_filter) == 1
    assert results_filter[0]["category"] == "공고"

    # 4. 연도 필터 검색
    results_year = engine.search("민주", year="1987")
    assert len(results_year) == 1
    results_year_empty = engine.search("민주", year="1999")
    assert len(results_year_empty) == 0

    # 5. 다중 어절 검색
    results_multi = engine.search("민주항쟁 특별")
    assert len(results_multi) >= 1

    # 6. 한글 복합어 부분 일치 ("총학생회" 중 "학생회" 검색)
    results_sub = engine.search("학생회")
    assert len(results_sub) >= 1
    assert "총학생회" in results_sub[0]["headline"]

    # 7. 2음절 단어 검색 ("선거", "등록")
    results_2char = engine.search("선거")
    assert len(results_2char) >= 1
    assert "선거" in results_2char[0]["headline"]
    assert "<mark" in results_2char[0]["highlight_snippet"]
    assert "입후보자 등록" in results_2char[0]["body_text"]

    # 8. get_article_details 메서드 검증
    details = engine.get_article_details("art_01", output_dir=out_dir)
    assert details is not None
    assert details["headline"] == "6월 민주항쟁 기념 특별 학술제"
    assert "학술 심포지엄" in details["body_text"]
    assert details["issue_date"] == "1987-06-10"
    assert details["page_num"] == 1


def test_search_engine_html_escaping_hanja_expansion_and_dynamic_filters(tmp_path: Path):
    db_path = tmp_path / "test_search_ext.sqlite"
    engine = ArticleSearchEngine(db_path)

    page = PageLayoutResult(
        issue_date="1992-04-20",
        page_num=2,
        issue_number="제180호",
        masthead="大學新聞",
        articles=[
            Article(
                id="art_hanja_xss",
                headline="總學生會(총학생회) <긴급> 공고",
                byline="편집국",
                category="특별기획",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=100, xmin=100, ymax=400, xmax=500))],
                body_text="오늘 總學生會에서 <script>alert(1)</script> 투표 일정을 발표했다.",
            )
        ],
    )
    engine.index_page_articles(page, tmp_path / "1992-04-20_p02")

    # 1. 동적 필터 옵션 조회 검증
    opts = engine.get_filter_options()
    assert "특별기획" in opts["categories"]
    assert "1992" in opts["years"]

    # 2. 본문이 순수 한자 '總學生會'여도 한글 '총학생회' 검색 및 FTS/LIKE 스니펫 HTML 이스케이프 검증
    res_hangul = engine.search("총학생회")
    assert len(res_hangul) == 1
    assert "<script>" not in res_hangul[0]["highlight_snippet"]
    assert "&lt;script&gt;" in res_hangul[0]["highlight_snippet"] or "<mark" in res_hangul[0]["highlight_snippet"]

    # 3. 2글자 LIKE 폴백에서도 <script> 이스케이프 보장
    res_2char = engine.search("투표")
    assert len(res_2char) == 1
    assert "<script>" not in res_2char[0]["highlight_snippet"]
    assert "&lt;script&gt;" in res_2char[0]["highlight_snippet"]
    assert "<mark" in res_2char[0]["highlight_snippet"]


def test_search_engine_exact_asset_id_matching(tmp_path: Path):
    db_path = tmp_path / "test_asset_match.sqlite"
    engine = ArticleSearchEngine(db_path)
    out_dir = tmp_path / "1988-05-15_p01"
    vis_dir = out_dir / "visual_assets"
    vis_dir.mkdir(parents=True)
    (vis_dir / "img_10_photo.jpg").write_bytes(b"img10")
    (vis_dir / "img_1_photo.jpg").write_bytes(b"img1")

    page = PageLayoutResult(
        issue_date="1988-05-15",
        page_num=1,
        articles=[Article(id="art_01", headline="사진 매칭 테스트", body_text="본문 내용", attached_image_ids=["img_1"])],
    )
    meta_dict = page.model_dump()
    meta_dict["visual_assets"] = [{"id": "img_1", "asset_type": "photo", "caption": "1번 사진"}]
    (out_dir / "page_meta.json").write_text(__import__("json").dumps(meta_dict, ensure_ascii=False), encoding="utf-8")
    engine.index_page_articles(page, out_dir)

    det = engine.get_article_details("art_01", output_dir=out_dir)
    assert det is not None
    assert len(det["attached_images"]) == 1
    assert det["attached_images"][0]["path"].endswith("img_1_photo.jpg")


