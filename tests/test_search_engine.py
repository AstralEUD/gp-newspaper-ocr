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

