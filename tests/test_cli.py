import json
import sys
from pathlib import Path
from PIL import Image

from gp_newspaper_ocr import cli
from gp_newspaper_ocr.config import settings


def test_cli_scan_stats_build_site_and_wordcloud(tmp_path: Path, monkeypatch, capsys):
    in_dir = tmp_path / "input"
    out_dir = tmp_path / "output"
    in_dir.mkdir()
    out_dir.mkdir()
    db_path = out_dir / "state.sqlite"

    monkeypatch.setattr(settings, "dataset_input_dir", in_dir)
    monkeypatch.setattr(settings, "dataset_output_dir", out_dir)
    monkeypatch.setattr(settings, "checkpoint_db_path", db_path)
    monkeypatch.setattr(settings, "price_input_per_1m", 2.0)
    monkeypatch.setattr(settings, "price_output_per_1m", 8.0)

    # 1. 중복 이미지 2개 생성 후 CLI scan 실행 (scanner 연동으로 1건만 신규 등록되어야 함)
    img_a = in_dir / "1988.05.15_1면.jpg"
    img_b = in_dir / "1988.05.15_1면_dup.jpg"
    Image.new("RGB", (50, 50), (240, 240, 240)).save(img_a, format="JPEG")
    img_b.write_bytes(img_a.read_bytes())

    monkeypatch.setattr(sys, "argv", ["newspaper-ocr", "scan", "--dir", str(in_dir)])
    cli.main()
    scan_out = capsys.readouterr().out
    assert "중복 차단 1건" in scan_out
    assert "DB 신규 등록 1건" in scan_out

    # 2. 가짜 산출물 지면 2개 생성 후 build-site + wordcloud + stats 검증
    for pnum, cat in [(1, "정치"), (2, "학술")]:
        pdir = out_dir / f"1988-05-15_p0{pnum}"
        (pdir / "visual_assets").mkdir(parents=True)
        meta = {
            "issue_date": "1988-05-15",
            "page_num": pnum,
            "issue_number": "150호",
            "masthead": "대학신문",
            "articles": [
                {
                    "id": f"art_0{pnum}",
                    "headline": f"總學生會(총학생회) 민주화 심포지엄 {pnum}",
                    "category": cat,
                    "body_text": "민주화 심포지엄 등록금 동결 총학생회 장학금 토론.",
                    "attached_image_ids": [],
                }
            ],
            "visual_assets": [],
        }
        (pdir / "page_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    # build-site
    site_target = tmp_path / "built_site"
    monkeypatch.setattr(sys, "argv", ["newspaper-ocr", "build-site", "--title", "CLI 아카이브", "--out", str(site_target)])
    cli.main()
    assert (site_target / "index.html").exists()
    assert (site_target / "archive_dataset.js").exists()

    # wordcloud
    wc_target = tmp_path / "wc_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "newspaper-ocr",
            "wordcloud",
            "--out",
            str(wc_target),
            "--min-tf",
            "1",
            "--max-df-ratio",
            "1.0",
            "--dpi",
            "300",
            "--bundle",
        ],
    )
    cli.main()
    assert (wc_target / "wordcloud_300dpi.png").exists()
    assert (wc_target / "wordcloud_vector.svg").exists()
    assert (wc_target / "word_frequencies.csv").exists()
    assert (wc_target / "wordcloud_publication_bundle.zip").exists()

    # stats (with pricing enabled)
    from gp_newspaper_ocr.orchestrator.db import CheckpointDatabase
    db = CheckpointDatabase(db_path)
    db.record_usage("t1", "vlm_layout", "gemini-4-hydrogen", 500_000, 100_000, 600_000)

    monkeypatch.setattr(sys, "argv", ["newspaper-ocr", "stats"])
    cli.main()
    stats_out = capsys.readouterr().out
    assert "예상 총 청구 비용" in stats_out
    assert "gemini-4-hydrogen" in stats_out

    # zip-all 은 page_meta.json 이 없는 비지면 폴더(_legacy_backup, merged_stories 등)를 건너뛰어야 함
    (out_dir / "_legacy_backup").mkdir()
    (out_dir / "merged_stories").mkdir(exist_ok=True)
    monkeypatch.setattr(sys, "argv", ["newspaper-ocr", "zip-all"])
    cli.main()
    zip_out = capsys.readouterr().out
    assert "대상 지면 폴더: 2개" in zip_out
    assert "_legacy_backup" not in zip_out

    # export-ndsoft CLI 동작 검증
    nd_out = tmp_path / "cli_ndsoft"
    monkeypatch.setattr(
        sys,
        "argv",
        ["newspaper-ocr", "export-ndsoft", "--out", str(nd_out), "--encoding", "utf-8-sig", "--zip"],
    )
    cli.main()
    nd_stdout = capsys.readouterr().out
    assert "ND소프트 이관 패키지 완료" in nd_stdout
    assert (nd_out / "ndsoft_articles_import.csv").is_file()
    assert (nd_out / "ndsoft_export_bundle.zip").is_file()
