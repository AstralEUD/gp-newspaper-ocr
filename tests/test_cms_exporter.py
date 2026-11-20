import pytest
from pathlib import Path
from PIL import Image

from gp_newspaper_ocr.models.schemas import (
    Box,
    LayoutSegment,
    Article,
    ImageAsset,
    PageLayoutResult,
)
from gp_newspaper_ocr.extractor.image_utils import save_page_assets
from gp_newspaper_ocr.exporter.cms_exporter import (
    match_article_images,
    generate_cms_article_payload,
    export_dataset_cms_bundle,
)


def test_match_article_images_and_cms_payload(tmp_path: Path):
    dummy_img = Image.new("RGB", (1000, 1400), color=(255, 255, 255))

    page_res = PageLayoutResult(
        issue_date="1988-05-15",
        page_num=1,
        issue_number="제150호",
        masthead="大學新聞",
        articles=[
            Article(
                id="art_01",
                headline="[학술 심포지엄] 대학 교육의 미래",
                subtitle="전국 학장단 150명 참석",
                byline="김진우 기자",
                category="학술/보도",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=150, xmin=400, ymax=400, xmax=950))],
                body_text="학술 심포지엄이 열렸다.\n많은 학자들이 모여 미래 교육을 논의했다.",
                attached_image_ids=["img_01"],
            )
        ],
        visual_assets=[
            ImageAsset(
                id="img_01",
                asset_type="photo",
                shape_type="rectangle",
                box=Box(ymin=150, xmin=50, ymax=350, xmax=380),
                caption="심포지엄 현장 사진",
            )
        ],
    )

    out_dir = tmp_path / "1988-05-15_p01"
    save_page_assets(dummy_img, page_res, out_dir)

    target_art = page_res.articles[0]
    featured, gallery = match_article_images(target_art, page_res, out_dir)

    assert featured is not None
    assert featured.asset_id == "img_01"
    assert featured.caption == "심포지엄 현장 사진"
    assert featured.is_featured is True

    # CMS 페이로드 검증
    payload = generate_cms_article_payload(target_art, page_res, out_dir)
    assert payload.title == "[학술 심포지엄] 대학 교육의 미래"
    assert payload.author == "김진우 기자"
    assert "<figure class=\"article-featured-image" in payload.content_html
    assert "심포지엄 현장 사진" in payload.content_html
    assert "<figcaption" in payload.content_html
    assert payload.featured_media.asset_id == "img_01"

    # 벌크 번들 생성 검증
    bundle_path = export_dataset_cms_bundle(tmp_path)
    assert bundle_path.exists()
    assert bundle_path.stat().st_size > 0


def test_cms_gallery_media_default_prefix_not_none(tmp_path: Path):
    dummy_img = Image.new("RGB", (1000, 1400), color=(255, 255, 255))
    page_res = PageLayoutResult(
        issue_date="1988-05-15",
        page_num=1,
        articles=[
            Article(
                id="art_01",
                headline="다중 사진 기사",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=100, xmin=100, ymax=500, xmax=900))],
                body_text="첫 번째 문단입니다.\n두 번째 문단입니다.\n세 번째 문단입니다.",
                attached_image_ids=["img_01", "img_02"],
            )
        ],
        visual_assets=[
            ImageAsset(id="img_01", asset_type="photo", shape_type="rectangle", box=Box(ymin=100, xmin=100, ymax=200, xmax=200), caption="대표"),
            ImageAsset(id="img_02", asset_type="photo", shape_type="rectangle", box=Box(ymin=250, xmin=100, ymax=350, xmax=200), caption="본문삽입"),
        ],
    )
    out_dir = tmp_path / "1988-05-15_p01"
    save_page_assets(dummy_img, page_res, out_dir)
    payload = generate_cms_article_payload(page_res.articles[0], page_res, out_dir, media_url_prefix=None)
    assert len(payload.gallery_media) == 1
    assert "None/" not in payload.content_html
    assert "/media/visual_assets/" in payload.content_html


def test_cms_exporter_sha256_cache_and_unique_asset_assignment(tmp_path: Path):
    from gp_newspaper_ocr.exporter.cms_exporter import (
        _compute_file_sha256,
        _FILE_SHA256_CACHE,
        export_page_cms_articles,
    )

    dummy_img = Image.new("RGB", (1000, 1400), color=(255, 255, 255))
    page_res = PageLayoutResult(
        issue_date="1988-05-15",
        page_num=2,
        articles=[
            Article(
                id="art_01",
                headline="첫 번째 기사",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=100, xmin=100, ymax=300, xmax=500))],
                body_text="첫 기사 본문",
                attached_image_ids=[],
            ),
            Article(
                id="art_02",
                headline="두 번째 기사",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=100, xmin=100, ymax=300, xmax=500))],
                body_text="둘째 기사 본문",
                attached_image_ids=[],
            ),
        ],
        visual_assets=[
            ImageAsset(
                id="img_shared",
                asset_type="photo",
                shape_type="rectangle",
                box=Box(ymin=120, xmin=120, ymax=260, xmax=300),
                caption="근접 사진",
            )
        ],
    )
    out_dir = tmp_path / "1988-05-15_p02"
    save_page_assets(dummy_img, page_res, out_dir)
    payloads = export_page_cms_articles(page_res, out_dir)
    assert len(payloads) == 2
    # 첫 기사가 근접 사진을 가져가면 두 번째 기사에는 중복 배정되지 않아야 함
    assert payloads[0].featured_media is not None
    assert payloads[0].featured_media.asset_id == "img_shared"
    assert payloads[1].featured_media is None

    # SHA-256 캐시 동작 확인
    _FILE_SHA256_CACHE.clear()
    sample_file = out_dir / "page_meta.json"
    h1 = _compute_file_sha256(sample_file)
    assert len(h1) == 64
    assert len(_FILE_SHA256_CACHE) == 1
    h2 = _compute_file_sha256(sample_file)
    assert h1 == h2


def test_cms_html_escaping_and_webhook(tmp_path: Path, monkeypatch):
    from gp_newspaper_ocr.exporter.cms_exporter import send_cms_webhook

    dummy_img = Image.new("RGB", (600, 800), color=(255, 255, 255))
    page_res = PageLayoutResult(
        issue_date="1988-05-15",
        page_num=1,
        articles=[
            Article(
                id="art_xss",
                headline="제목 <script>alert(1)</script>",
                subtitle="부제 <img onerror=alert(2)>",
                body_text="본문 <script>bad()</script> & 정상 텍스트",
                attached_image_ids=["img_01"],
            )
        ],
        visual_assets=[
            ImageAsset(
                id="img_01",
                asset_type="photo",
                shape_type="rectangle",
                box=Box(ymin=100, xmin=100, ymax=300, xmax=300),
                caption="사진 캡션 <script>x()</script> & 설명",
            )
        ],
    )
    out_dir = tmp_path / "1988-05-15_p01"
    save_page_assets(dummy_img, page_res, out_dir)
    payload = generate_cms_article_payload(page_res.articles[0], page_res, out_dir)

    assert "<script>" not in payload.content_html
    assert "<img onerror=" not in payload.content_html
    assert "&lt;script&gt;bad()&lt;/script&gt; &amp; 정상 텍스트" in payload.content_html

    # URL 검증 및 Webhook POST 동작 확인
    with pytest.raises(ValueError, match="http://"):
        send_cms_webhook({"title": "test"}, "ftp://invalid.example.com")

    sent = []

    class FakeResp:
        is_success = True
        status_code = 200
        text = '{"ok": true}'

    class FakeWebhookClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, headers=None, json=None):
            sent.append((url, headers, json))
            return FakeResp()

    monkeypatch.setattr("gp_newspaper_ocr.exporter.cms_exporter.httpx.Client", FakeWebhookClient)
    res = send_cms_webhook(payload.model_dump(), "https://cms.example.ac.kr/webhook", bearer_token="sec-tok")
    assert res["ok"] is True
    assert res["status_code"] == 200
    assert sent[0][1]["Authorization"] == "Bearer sec-tok"


def test_cms_explicit_prereservation_and_empty_body_gallery(tmp_path: Path):
    from gp_newspaper_ocr.exporter.cms_exporter import export_page_cms_articles

    dummy_img = Image.new("RGB", (600, 800), color=(255, 255, 255))
    # Art 1은 사진 박스 바로 옆에 있지만 attached_image_ids=[], Art 2가 img_01을 명시 연결함
    page_res = PageLayoutResult(
        issue_date="1985-10-01",
        issue_number="제40호",
        masthead="안동대신문",
        page_num=2,
        articles=[
            Article(
                id="art_01",
                headline="첫번째 기사 (사진 없음)",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=100, xmin=100, ymax=300, xmax=350))],
                body_text="첫 기사 본문입니다.",
                attached_image_ids=[],
            ),
            Article(
                id="art_02",
                headline="포토뉴스 (본문 비어있음)",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=500, xmin=100, ymax=700, xmax=350))],
                body_text="",
                attached_image_ids=["img_01", "img_02"],
            ),
        ],
        visual_assets=[
            ImageAsset(
                id="img_01",
                asset_type="photo",
                shape_type="rectangle",
                box=Box(ymin=120, xmin=120, ymax=250, xmax=300),
                caption="둘째 기사 대표 사진 캡션",
            ),
            ImageAsset(
                id="img_02",
                asset_type="photo",
                shape_type="rectangle",
                box=Box(ymin=520, xmin=120, ymax=650, xmax=300),
                caption="둘째 기사 보조 사진 캡션",
            ),
        ],
    )
    out_dir = tmp_path / "1985-10-01_p02"
    save_page_assets(dummy_img, page_res, out_dir)
    payloads = export_page_cms_articles(page_res, out_dir)

    assert len(payloads) == 2
    assert payloads[0].featured_media is None  # Art 1이 Art 2의 명시 사진을 가로채면 안 됨
    assert payloads[1].featured_media is not None and payloads[1].featured_media.asset_id == "img_01"
    assert len(payloads[1].gallery_media) == 1 and payloads[1].gallery_media[0].asset_id == "img_02"
    # 본문이 비어 있는 포토뉴스도 gallery_media HTML과 마크다운을 빠뜨리지 않아야 함
    assert "img_02" in payloads[1].content_html
    assert "둘째 기사 보조 사진 캡션" in payloads[1].content_html
    assert "둘째 기사 보조 사진 캡션" in payloads[1].content_markdown


def test_ndsoft_exporter_html_zip_and_bundle_encodings(tmp_path: Path):
    import csv
    import zipfile
    from gp_newspaper_ocr.exporter.cms_exporter import build_page_cms_payloads
    from gp_newspaper_ocr.exporter.ndsoft_exporter import (
        build_ndsoft_article_html,
        build_ndsoft_single_article_zip,
        export_ndsoft_bundle,
    )

    dummy_img = Image.new("RGB", (600, 800), color=(255, 255, 255))
    page_res = PageLayoutResult(
        issue_date="1981-06-15",
        issue_number="제15호",
        masthead="안동학보",
        page_num=1,
        articles=[
            Article(
                id="art_01",
                headline="학생회 출범 & 축제 <안내>",
                subtitle="새 집행부 구성",
                byline="김기자",
                category="보도",
                body_text="첫째 문단 본문입니다.\n\n둘째 문단 본문입니다.",
                attached_image_ids=["img_01", "img_02"],
            )
        ],
        visual_assets=[
            ImageAsset(
                id="img_01",
                asset_type="photo",
                shape_type="rectangle",
                box=Box(ymin=100, xmin=100, ymax=260, xmax=300),
                caption="◀ 학생회장 취임사 장면",
            ),
            ImageAsset(
                id="img_02",
                asset_type="photo",
                shape_type="rectangle",
                box=Box(ymin=300, xmin=100, ymax=460, xmax=300),
                caption="대동제 전야제 행사",
            ),
        ],
    )
    page_dir = tmp_path / "1981-06-15_p01"
    save_page_assets(dummy_img, page_res, page_dir)
    # 시스템 백업 폴더는 무시되어야 함
    (tmp_path / "_legacy_backup").mkdir()

    payloads = build_page_cms_payloads(page_res, page_dir)
    html_snippet = build_ndsoft_article_html(payloads[0])
    assert "<figure class=\"nd-photo-figure\"" in html_snippet
    assert "◀ 학생회장 취임사 장면" in html_snippet
    assert "대동제 전야제 행사" in html_snippet
    assert "[출전] 안동학보 제15호 (1981-06-15) 1면" in html_snippet

    zip_bytes = build_ndsoft_single_article_zip(payloads[0])
    import io
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = zf.namelist()
        assert any(n.endswith("_ndsoft.html") for n in names)
        assert any(n.endswith("_ndsoft.txt") for n in names)
        assert any(n.startswith("images/") for n in names)

    for enc in ("utf-8-sig", "cp949"):
        out_nd = tmp_path / f"nd_{enc}"
        res = export_ndsoft_bundle(
            tmp_path,
            out_dir=out_nd,
            encoding=enc,
            completed_only=False,
            create_zip=True,
        )
        assert res["page_count"] == 1
        assert res["article_count"] == 1
        assert res["image_count"] == 2
        assert res["csv_path"].is_file()
        assert res["media_manifest_path"].is_file()
        assert res["preview_html_path"].is_file()
        assert res["readme_path"].is_file()
        assert res["zip_path"].is_file()

        with open(res["csv_path"], "r", encoding=enc, newline="") as f:
            rows = list(csv.DictReader(f))
            assert len(rows) == 1
            assert rows[0]["대표이미지캡션"] == "◀ 학생회장 취임사 장면"
            assert "대동제 전야제 행사" in rows[0]["전체캡션목록"]



