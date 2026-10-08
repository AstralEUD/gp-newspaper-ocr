import json
from pathlib import Path
from gp_newspaper_ocr.models.schemas import PageLayoutResult, Article, Box
from gp_newspaper_ocr.exporter.catalog import generate_archive_catalog


def test_generate_archive_catalog(tmp_path: Path):
    page_dir = tmp_path / "1994-10-18_p01"
    page_dir.mkdir()
    articles_dir = page_dir / "articles"
    articles_dir.mkdir()

    meta = PageLayoutResult(
        masthead="테스트신문",
        issue_date="1994-10-18",
        issue_number="100호",
        page_num=1,
        articles=[
            Article(
                id="art_01",
                headline="헤드라인 테스트",
                category="보도",
                body_text="테스트 본문 내용입니다.",
                segments=[Box(ymin=100, xmin=100, ymax=300, xmax=300)],
            )
        ],
        visual_assets=[],
    )

    meta_file = page_dir / "page_meta.json"
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(meta.model_dump(), f, ensure_ascii=False)

    txt_file = page_dir / "article_art_01.txt"
    txt_file.write_text("테스트 본문", encoding="utf-8")

    csv_path, json_path = generate_archive_catalog(tmp_path)

    assert csv_path.exists()
    assert json_path.exists()

    with open(json_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    assert len(records) == 1
    assert records[0]["headline"] == "헤드라인 테스트"
    assert records[0]["masthead"] == "테스트신문"
    assert records[0]["char_count"] == len("테스트 본문 내용입니다.")
