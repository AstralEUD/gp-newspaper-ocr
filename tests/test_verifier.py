import pytest
from gp_newspaper_ocr.models.schemas import Article, PageLayoutResult, Box
from gp_newspaper_ocr.engine.verifier import (
    AITextVerifier,
    OCRCorrectionItem,
    ArticleVerificationReport,
    PageVerificationSummary,
)


def test_ai_text_verifier_mock():
    verifier = AITextVerifier(mock_mode=True)

    art = Article(
        id="art_01",
        headline="학과 평가제 대합의 의사",
        body_text="올해는 대합의 평가 희망 의사에 따라 실시한다.",
        segments=[Box(ymin=10, xmin=10, ymax=100, xmax=100)],
    )

    report = verifier.verify_article(art)
    assert report.article_id == "art_01"
    assert report.has_corrections is True
    assert report.corrections_count == 1
    assert "대학의" in report.verified_body_text
    assert report.corrections[0].original_snippet == "대합의"
    assert report.corrections[0].corrected_snippet == "대학의"


def test_ai_text_verifier_page_summary():
    verifier = AITextVerifier(mock_mode=True)

    page = PageLayoutResult(
        masthead="안동대신문",
        issue_date="1994-10-18",
        issue_number="201호",
        page_num=1,
        articles=[
            Article(
                id="art_01",
                headline="제목",
                body_text="대합의 학생들",
                segments=[Box(ymin=10, xmin=10, ymax=100, xmax=100)],
            ),
            Article(
                id="art_02",
                headline="정상 기사",
                body_text="정상적인 기사 본문입니다.",
                segments=[Box(ymin=10, xmin=10, ymax=100, xmax=100)],
            ),
        ],
        visual_assets=[],
    )

    updated_page, summary = verifier.verify_page_articles(page)
    assert summary.total_articles == 2
    assert summary.corrected_articles_count == 1
    assert summary.total_corrections == 1
    assert "대학의" in updated_page.articles[0].body_text
