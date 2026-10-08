import json
import pytest
from pathlib import Path
from gp_newspaper_ocr.models.schemas import Article, ContinuationInfo, PageLayoutResult
from gp_newspaper_ocr.orchestrator.continuity import (
    calculate_headline_similarity,
    find_and_merge_continued_articles,
)


def test_calculate_headline_similarity():
    hl1 = "[학술 심포지엄] 21세기 대학 교육의 미래와 과제 심층 토론"
    hl2 = "대학 교육의 미래와 과제 토론 (1면에서 계속)"
    sim = calculate_headline_similarity(hl1, hl2)
    assert sim >= 0.40

    # 전혀 다른 기사
    hl3 = "야구부 전국대학선수권 우승"
    sim_diff = calculate_headline_similarity(hl1, hl3)
    assert sim_diff < 0.10


def test_continuity_merger_with_audit_and_confidence(tmp_path: Path):
    dataset_dir = tmp_path / "output_dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # 1면
    p1_dir = dataset_dir / "1988-05-15_p01"
    p1_dir.mkdir()
    page1 = PageLayoutResult(
        issue_date="1988-05-15",
        page_num=1,
        masthead="大學新聞",
        articles=[
            Article(
                id="art_01",
                headline="[학술 심포지엄] 대학 교육의 미래",
                body_text="14일 심포지엄이 열렸다.",
                continuation=ContinuationInfo(direction="to_page", target_page=3, note="3면에 계속"),
            )
        ],
    )
    with open(p1_dir / "page_meta.json", "w", encoding="utf-8") as f:
        f.write(page1.model_dump_json())

    # 3면 (명시적 from_page 양방향 연결)
    p3_dir = dataset_dir / "1988-05-15_p03"
    p3_dir.mkdir()
    page3 = PageLayoutResult(
        issue_date="1988-05-15",
        page_num=3,
        masthead="大學新聞",
        articles=[
            Article(
                id="art_31",
                headline="대학 교육의 미래 심층 논의 (1면에서 계속)",
                body_text="이날 토론회에서는 다양한 의견이 제시되었다.",
                continuation=ContinuationInfo(direction="from_page", target_page=1, note="1면에서 계속"),
            )
        ],
    )
    with open(p3_dir / "page_meta.json", "w", encoding="utf-8") as f:
        f.write(page3.model_dump_json())

    merged_results = find_and_merge_continued_articles(dataset_dir)
    assert len(merged_results) == 1
    m = merged_results[0]
    assert m["from_page"] == 1
    assert m["to_page"] == 3
    assert m["status"] == "verified_high"
    assert m["confidence_score"] >= 0.85
    assert Path(m["file_path"]).exists()

    # 감사 보고서 검증
    audit_path = dataset_dir / "merged_stories" / "continuity_audit_report.json"
    assert audit_path.exists()
    with open(audit_path, "r", encoding="utf-8") as af:
        audit_data = json.load(af)
    assert audit_data["total_continuity_links_found"] == 1
    assert audit_data["verified_high_count"] == 1
