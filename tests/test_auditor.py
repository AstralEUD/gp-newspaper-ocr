import json
import pytest
from pathlib import Path
from gp_newspaper_ocr.orchestrator.auditor import audit_archive_issues


def test_audit_archive_issues_missing_pages(tmp_path: Path):
    # 가상 산출물 생성: 1면, 2면, 4면 존재 (3면 누락)
    p1 = tmp_path / "1994-10-18_p01"
    p2 = tmp_path / "1994-10-18_p02"
    p4 = tmp_path / "1994-10-18_p04"

    for p, num in [(p1, 1), (p2, 2), (p4, 4)]:
        p.mkdir(parents=True)
        meta = {
            "issue_date": "1994-10-18",
            "page_num": num,
            "issue_number": "201호",
            "masthead": "대학신문",
            "articles": [{"id": f"art_{num}", "headline": f"제목 {num}", "body_text": "본문"}],
            "visual_assets": [],
        }
        with open(p / "page_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f)

    reports = audit_archive_issues(tmp_path)
    assert len(reports) == 1
    rep = reports[0]
    assert rep.total_pages_found == 3
    assert rep.pages_list == [1, 2, 4]
    assert rep.missing_pages == [3]
    assert rep.is_complete is False
    assert any("빠진 지면이 있습니다: [3]" in w for w in rep.warnings)


def test_audit_archive_issues_complete(tmp_path: Path):
    # 가상 산출물 생성: 1면, 2면 (누락 없음)
    p1 = tmp_path / "1994-10-18_p01"
    p2 = tmp_path / "1994-10-18_p02"

    for p, num in [(p1, 1), (p2, 2)]:
        p.mkdir(parents=True)
        meta = {
            "issue_date": "1994-10-18",
            "page_num": num,
            "issue_number": "201호",
            "masthead": "대학신문",
            "articles": [],
            "visual_assets": [],
        }
        with open(p / "page_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f)

    reports = audit_archive_issues(tmp_path)
    assert len(reports) == 1
    rep = reports[0]
    assert rep.missing_pages == []
    assert rep.is_complete is True
