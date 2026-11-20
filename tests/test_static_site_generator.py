import json
from pathlib import Path
from PIL import Image

from gp_newspaper_ocr.exporter.static_site_generator import generate_static_archive_website


def test_static_site_generator_global_assets_escaping_and_external_js(tmp_path: Path):
    out_dataset = tmp_path / "output_dataset"
    p_dir = out_dataset / "1988-05-15_p01"
    vis_dir = p_dir / "visual_assets"
    vis_dir.mkdir(parents=True)

    # 글로벌 접두사 파일명 및 PDF 자동 임베드 이미지 저장
    img1 = vis_dir / "1988-05-15_p01_img_01_photo.png"
    img2 = vis_dir / "1988-05-15_p01_img_auto_emb_02_other.jpg"
    Image.new("RGB", (60, 60), (200, 100, 50)).save(img1, format="PNG")
    Image.new("RGB", (60, 60), (50, 100, 200)).save(img2, format="JPEG")
    Image.new("RGB", (120, 160), (240, 240, 240)).save(p_dir / "debug_overlay.jpg", format="JPEG")

    # XSS 위험 문자열을 포함한 메타데이터
    evil_title = '<script>alert("xss")</script> 대학신문'
    meta = {
        "issue_date": "1988-05-15",
        "page_num": 1,
        "issue_number": "제150호",
        "masthead": "大學新聞",
        "articles": [
            {
                "id": "art_01",
                "headline": "학생회 <긴급> 성명 & 공고",
                "subtitle": "부제 <test>",
                "byline": "김기자",
                "category": "보도",
                "body_text": "본문에 <b>HTML 태그</b>와 </script> 문자열 포함.",
                "attached_image_ids": ["img_01", "img_auto_emb_02"],
            }
        ],
        "visual_assets": [
            {"id": "img_01", "asset_type": "photo", "caption": "<img onerror=alert(1)> 현장 사진"},
            {"id": "img_auto_emb_02", "asset_type": "other", "caption": "PDF 원본 내장 사진"},
        ],
    }
    (p_dir / "page_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    site_dir = generate_static_archive_website(
        out_dataset,
        export_target_dir=tmp_path / "static_site",
        site_title=evil_title,
    )

    index_html = (site_dir / "index.html").read_text(encoding="utf-8")
    dataset_json = json.loads((site_dir / "archive_dataset.json").read_text(encoding="utf-8"))
    dataset_js = (site_dir / "archive_dataset.js").read_text(encoding="utf-8")

    # 1. 글로벌 접두사 및 img_auto_emb_* 자산 복사 검증
    attached = dataset_json[0]["articles"][0]["attached_images"]
    assert len(attached) == 2
    assert (site_dir / attached[0]["url"]).exists()
    assert (site_dir / attached[1]["url"]).exists()

    # 2. index.html에 전체 JSON 중복 임베딩 제거 + 외부 script src 사용 검증
    assert '<script src="archive_dataset.js"></script>' in index_html
    assert "학생회 <긴급> 성명" not in index_html
    assert "window.__ARCHIVE_DATA__ =" in dataset_js
    assert "<\\/script>" in dataset_js

    # 3. HTML 제목 이스케이프 및 JS escapeHtml / 페이징 / Escape 키 핸들러 검증
    assert "<title>&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt; 대학신문</title>" in index_html
    assert '<script>alert("xss")</script>' not in index_html
    assert "function escapeHtml" in index_html
    assert "PAGE_SIZE = 48" in index_html
    assert 'e.key === "Escape"' in index_html
