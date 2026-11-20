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


def test_audit_issue_number_normalization_and_quality_warnings(tmp_path: Path):
    # "제201호", "201호", None 이 섞여도 동일 날짜의 동일 호수로 병합되며 품질 지표가 집계되어야 함
    pages = [
        ("1994-10-18_p01", 1, "제201호", [{"id": "a1", "headline": "1면", "body_text": "[판독불가] 본문"}], [{"id": "img_missing", "asset_type": "photo"}]),
        ("1994-10-18_p02", 2, "201호", [{"id": "a2", "headline": "2면", "body_text": ""}], []),
    ]
    for folder, pnum, iss_no, arts, vass in pages:
        d = tmp_path / folder
        d.mkdir(parents=True)
        meta = {
            "issue_date": "1994-10-18",
            "page_num": pnum,
            "issue_number": iss_no,
            "masthead": "대학신문",
            "articles": arts,
            "visual_assets": vass,
        }
        (d / "page_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    reports = audit_archive_issues(tmp_path)
    assert len(reports) == 1
    rep = reports[0]
    assert rep.issue_identifier == "1994-10-18_201호"
    assert rep.empty_article_count == 1
    assert rep.unreadable_marker_count == 1
    assert rep.missing_asset_files_count == 1
    assert len(rep.quality_warnings) == 3


def test_audit_masthead_hanja_hangul_merge_duplicate_page_and_exact_asset_id(tmp_path: Path):
    # "안동대학보"(1면), "安東大學報"(2면), 중복 1면 폴더, 그리고 img_10만 있을 때 img_1은 누락으로 판별
    d1 = tmp_path / "1979-05-28_p01"
    d1_dup = tmp_path / "1979년_5월_28일_p01"
    d2 = tmp_path / "1979-05-28_p02"
    for d in (d1, d1_dup, d2):
        (d / "visual_assets").mkdir(parents=True)

    (d1 / "visual_assets" / "img_10_photo.jpg").write_bytes(b"img10")
    (d1 / "page_meta.json").write_text(json.dumps({
        "issue_date": "1979-05-28", "page_num": 1, "issue_number": "제1호", "masthead": "안동대학보",
        "articles": [], "visual_assets": [{"id": "img_1", "asset_type": "photo"}],
    }, ensure_ascii=False), encoding="utf-8")
    (d1_dup / "page_meta.json").write_text(json.dumps({
        "issue_date": "1979-05-28", "page_num": 1, "issue_number": "제1호", "masthead": "安東大學報",
        "articles": [], "visual_assets": [],
    }, ensure_ascii=False), encoding="utf-8")
    (d2 / "page_meta.json").write_text(json.dumps({
        "issue_date": "1979-05-28", "page_num": 2, "issue_number": "제1호", "masthead": "安東大學報",
        "articles": [], "visual_assets": [],
    }, ensure_ascii=False), encoding="utf-8")

    reports = audit_archive_issues(tmp_path)
    assert len(reports) == 1
    rep = reports[0]
    assert rep.missing_asset_files_count == 1
    assert any("중복된 지면 번호 발견" in w for w in rep.warnings)

