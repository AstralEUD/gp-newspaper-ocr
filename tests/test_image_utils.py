import json
import pytest
from pathlib import Path
from PIL import Image
import numpy as np

from gp_newspaper_ocr.models.schemas import (
    Point,
    Box,
    LayoutSegment,
    Article,
    ImageAsset,
    StandaloneContent,
    PageLayoutResult,
)
from gp_newspaper_ocr.extractor.image_utils import (
    denormalize_box,
    denormalize_polygon,
    crop_rectangle,
    crop_polygon_rgba,
    render_layout_overlay,
    save_page_assets,
)


def create_dummy_newspaper_image(width=1000, height=1400) -> Image.Image:
    """테스트용 합성 신문 지면 이미지를 생성합니다."""
    img = Image.new("RGB", (width, height), color=(245, 245, 240))
    return img


def test_denormalize_box():
    box = Box(ymin=100, xmin=200, ymax=500, xmax=600)
    left, top, right, bottom = denormalize_box(box, img_width=1000, img_height=2000)

    assert left == 200
    assert top == 200
    assert right == 600
    assert bottom == 1000


def test_denormalize_polygon():
    polygon = [Point(x=100, y=100), Point(x=500, y=500), Point(x=300, y=800)]
    pts = denormalize_polygon(polygon, img_width=1000, img_height=1000)
    assert pts == [(100, 100), (500, 500), (300, 800)]


def test_crop_rectangle():
    img = create_dummy_newspaper_image(1000, 1000)
    box = Box(ymin=100, xmin=100, ymax=300, xmax=400)
    cropped = crop_rectangle(img, box)
    assert cropped.size == (300, 200)


def test_crop_polygon_rgba():
    # 삼각형 형태의 폴리곤
    img = create_dummy_newspaper_image(1000, 1000)
    polygon = [
        Point(x=200, y=200),
        Point(x=400, y=200),
        Point(x=300, y=400),
    ]

    cropped_rgba = crop_polygon_rgba(img, polygon)

    # 1. RGBA 모드 확인
    assert cropped_rgba.mode == "RGBA"
    # 2. 크기 확인 (바운딩 박스: 200~400 x, 200~400 y -> 200x200)
    assert cropped_rgba.size == (200, 200)

    # 3. 마스크 알파 채널 값 검증
    # 삼각형 내부 중심점 (상대 좌표 (100, 50))은 불투명 (alpha == 255)
    # 삼각형 바깥 코너 (상대 좌표 y=150, x=10)는 투명 (alpha == 0)
    alpha_channel = np.array(cropped_rgba.split()[3])
    assert alpha_channel[50, 100] == 255
    assert alpha_channel[150, 10] == 0
    assert alpha_channel[150, 190] == 0


def test_render_overlay_and_save_page_assets(tmp_path: Path):
    img = create_dummy_newspaper_image(1000, 1400)

    page_result = PageLayoutResult(
        issue_date="1985-05-15",
        page_num=1,
        issue_number="제124호",
        masthead="대학신문",
        articles=[
            Article(
                id="art_01",
                headline="테스트 기사 제목",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=100, xmin=100, ymax=400, xmax=500))],
                body_text="테스트 본문 내용입니다.",
            )
        ],
        visual_assets=[
            ImageAsset(
                id="img_01",
                asset_type="photo",
                shape_type="rectangle",
                box=Box(ymin=500, xmin=100, ymax=700, xmax=400),
                caption="테스트 사진 캡션",
            ),
            ImageAsset(
                id="img_02_nukki",
                asset_type="illustration",
                shape_type="irregular",
                polygon=[Point(x=600, y=100), Point(x=800, y=100), Point(x=700, y=300)],
                caption="누끼 삽화",
            ),
        ],
        standalone_contents=[
            StandaloneContent(
                id="ad_01",
                content_type="advertisement",
                title="출판 광고",
                box=Box(ymin=800, xmin=100, ymax=950, xmax=900),
            )
        ],
    )

    out_dir = tmp_path / "1985-05-15_p01"
    res = save_page_assets(img, page_result, out_dir)

    assert (out_dir / "page_meta.json").exists()
    assert (out_dir / "page_full_transcript.txt").exists()
    assert (out_dir / "article_art_01.txt").exists()
    assert (out_dir / "img_01.jpg").exists()
    assert (out_dir / "img_02_nukki.png").exists()
    assert (out_dir / "ad_01.jpg").exists()
    assert (out_dir / "debug_overlay.jpg").exists()

    # 하위 구조화 폴더 검증
    assert (out_dir / "articles").is_dir()
    assert (out_dir / "visual_assets").is_dir()
    assert (out_dir / "standalone").is_dir()

    # 기사 텍스트 내 메타데이터 블록(발행일, 호수, 기자) 포함 여부 검증
    article_files = list((out_dir / "articles").glob("*.txt"))
    assert len(article_files) >= 1
    content = article_files[0].read_text(encoding="utf-8")
    assert "발행 일자     : 1985-05-15" in content
    assert "발행 호수     : 제124호" in content
    assert "신문 제호     : 대학신문" in content


    # ZIP 압축 생성 테스트
    from gp_newspaper_ocr.extractor.image_utils import create_page_zip
    zip_path = create_page_zip(out_dir)
    assert zip_path.exists()
    assert zip_path.stat().st_size > 0

    assert res["article_count"] == 1
    assert res["visual_asset_count"] == 2


def test_save_page_assets_with_embedded_image_matching(tmp_path: Path):
    from gp_newspaper_ocr.importer.pdf_importer import EmbeddedPDFImage

    img = create_dummy_newspaper_image(1000, 1400)

    # 400x250 원본 해상도의 내장 이미지 모의 생성
    native_photo = Image.new("RGB", (400, 250), color=(50, 150, 250))
    emb = EmbeddedPDFImage(
        index=0,
        box=Box(ymin=200.0, xmin=300.0, ymax=450.0, xmax=700.0),
        size=(400, 250),
        area_ratio=0.1,
        is_full_page=False,
        image=native_photo,
    )

    page_result = PageLayoutResult(
        issue_date="1988-03-01",
        page_num=2,
        articles=[],
        visual_assets=[
            ImageAsset(
                id="img_native",
                asset_type="photo",
                shape_type="rectangle",
                box=Box(ymin=202.0, xmin=298.0, ymax=448.0, xmax=701.0),  # 약간의 VLM 오차
                caption="원본 추출 테스트 사진",
            )
        ],
    )

    out_dir = tmp_path / "1988-03-01_p02"
    save_page_assets(
        image=img,
        page_result=page_result,
        output_dir=out_dir,
        embedded_images=[emb],
    )

    saved_photo = out_dir / "visual_assets" / "img_native_photo.jpg"
    assert saved_photo.exists()

    with Image.open(saved_photo) as saved_img:
        # 렌더링 지면 크롭이 아닌 PDF 원본 이미지의 400x250 해상도로 직접 저장되었는지 검증
        assert saved_img.size == (400, 250)


def test_save_page_assets_raw_bytes_and_failed_assets(tmp_path: Path):
    from gp_newspaper_ocr.importer.pdf_importer import EmbeddedPDFImage

    img = create_dummy_newspaper_image(800, 1000)
    # JPEG 매직 바이트가 포함된 더미 raw_bytes
    fake_jpeg_bytes = b"\xff\xd8\xff\xe0" + b"\x00" * 50 + b"\xff\xd9"
    emb = EmbeddedPDFImage(
        index=0,
        box=Box(ymin=100.0, xmin=100.0, ymax=300.0, xmax=400.0),
        size=(300, 200),
        area_ratio=0.1,
        is_full_page=False,
        image=Image.new("RGB", (300, 200)),
        raw_bytes=fake_jpeg_bytes,
        raw_format="JPEG",
    )

    page_result = PageLayoutResult(
        issue_date="1989-01-01",
        page_num=1,
        articles=[],
        visual_assets=[
            ImageAsset(
                id="img_raw",
                asset_type="photo",
                shape_type="rectangle",
                box=Box(ymin=100.0, xmin=100.0, ymax=300.0, xmax=400.0),
            ),
            ImageAsset(
                id="img_no_box",
                asset_type="photo",
                shape_type="rectangle",
                box=None,
            ),
        ],
    )

    out_dir = tmp_path / "1989-01-01_p01"
    res = save_page_assets(
        image=img,
        page_result=page_result,
        output_dir=out_dir,
        embedded_images=[emb],
    )

    # 1. raw_bytes가 직접 저장되었는지 검증 (재인코딩 없이 동일 바이트)
    saved_raw = out_dir / "visual_assets" / "img_raw_photo.jpg"
    assert saved_raw.exists()
    assert saved_raw.read_bytes() == fake_jpeg_bytes

    # 2. 좌표가 없는 자산이 failed_assets에 추적되었는지 검증
    assert len(res["failed_assets"]) == 1
    assert res["failed_assets"][0]["asset_id"] == "img_no_box"


def test_trim_visual_asset_borders_vectorized():
    from PIL import ImageDraw
    from gp_newspaper_ocr.extractor.image_utils import trim_visual_asset_borders

    # 300x300 이미지: 흰색 신문 여백(상/하/좌/우) + 중앙 어두운 사진 영역(x: 40..260, y: 30..240)
    img = Image.new("RGB", (300, 300), color=(250, 250, 250))
    draw = ImageDraw.Draw(img)
    # 중앙 사진 블록 (짙은 회색 톤)
    draw.rectangle([40, 30, 260, 240], fill=(70, 75, 80))
    # 좌/우 가장자리에 세로쓰기 글자 부스러기 얇은 선 시뮬레이션 (흰 여백 20px 바깥)
    draw.line([(5, 60), (5, 180)], fill=(40, 40, 40), width=2)
    draw.line([(295, 60), (295, 180)], fill=(40, 40, 40), width=2)

    trimmed = trim_visual_asset_borders(img)
    # 상/하/좌/우 여백과 외곽 부스러기가 제거되어 원래 300x300보다 작아지고 중앙 사진(~220x210)을 유지해야 함
    assert trimmed.width < 290 and trimmed.width >= 200
    assert trimmed.height < 280 and trimmed.height >= 190


def test_trim_visual_asset_borders_gutter_jump_on_newsprint_and_stale_cleanup(tmp_path: Path):
    from PIL import ImageDraw
    import numpy as np
    from gp_newspaper_ocr.extractor.image_utils import trim_visual_asset_borders

    # 1. 황변 노이즈(배경 ~220, 노이즈) + 중앙 망점 사진 + 상단/하단 캡션 행 + 우측 세로 본문 열 시뮬레이션
    rng = np.random.default_rng(42)
    base = np.clip(rng.normal(220.0, 7.0, size=(320, 360, 3)), 185, 250).astype(np.uint8)
    img = Image.fromarray(base)
    draw = ImageDraw.Draw(img)
    # 상단 본문 행 (y: 4..18) + 8px 여백 틈
    draw.rectangle([20, 4, 260, 18], fill=(60, 60, 60))
    # 하단 캡션 행 (y: 288..306) + 10px 여백 틈
    draw.rectangle([20, 288, 250, 306], fill=(60, 60, 60))
    # 우측 세로 본문 열 (x: 315..352) + 12px 여백 틈
    for row in range(30, 270, 18):
        draw.rectangle([315, row, 352, row + 10], fill=(65, 65, 65))
    # 중앙 실제 사진 프레임 (x: 20..295, y: 28..275)
    draw.rectangle([20, 28, 295, 275], fill=(75, 75, 75))

    trimmed = trim_visual_asset_borders(img)
    assert 240 <= trimmed.width <= 300
    assert 215 <= trimmed.height <= 265

    # 2. save_page_assets 재저장 시 삭제된 자산/이전 파일 정리 검증
    out_dir = tmp_path / "1979-05-28_p01"
    page_1 = PageLayoutResult(
        issue_date="1979-05-28",
        page_num=1,
        articles=[],
        visual_assets=[
            ImageAsset(id="img_01", asset_type="photo", box=Box(ymin=100, xmin=100, ymax=400, xmax=400)),
            ImageAsset(id="img_02", asset_type="illustration", box=Box(ymin=500, xmin=100, ymax=700, xmax=300)),
        ],
    )
    save_page_assets(img, page_1, out_dir, padding_ratio=0.02, auto_trim_text=False)
    assert (out_dir / "visual_assets" / "img_02_illustration.jpg").exists()

    # img_02 제거 후 재저장 시 기존 img_02 파일이 남아있지 않아야 함
    page_2 = PageLayoutResult(
        issue_date="1979-05-28",
        page_num=1,
        articles=[],
        visual_assets=[
            ImageAsset(id="img_01", asset_type="photo", box=Box(ymin=100, xmin=100, ymax=400, xmax=400)),
        ],
    )
    save_page_assets(img, page_2, out_dir, padding_ratio=0.02, auto_trim_text=False)
    assert (out_dir / "visual_assets" / "img_01_photo.jpg").exists()
    assert not (out_dir / "visual_assets" / "img_02_illustration.jpg").exists()
    assert not (out_dir / "img_02.jpg").exists()


def test_save_page_assets_cleans_stale_cms_legacy_and_resizes_overlay(tmp_path: Path):
    out_dir = tmp_path / "1979-05-28_p03"
    articles_dir = out_dir / "articles"
    articles_dir.mkdir(parents=True)
    # 과거 ID 체계 유령 파일 시뮬레이션
    (articles_dir / "article_01_cms.json").write_text("{}", encoding="utf-8")
    (out_dir / "article_article_01.txt").write_text("stale", encoding="utf-8")
    (out_dir / "ad_old.jpg").write_bytes(b"stale")
    (out_dir / "verification_summary.json").write_text("{}", encoding="utf-8")

    # 3000x4000 초고해상도 이미지 -> overlay는 max_dimension(2200) 이하로 리사이즈되어야 함
    hi_img = Image.new("RGB", (3000, 4000), color=(245, 245, 240))
    page = PageLayoutResult(
        issue_date="1979-05-28",
        page_num=3,
        articles=[
            Article(
                id="art_01",
                headline="새 기사",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=100, xmin=100, ymax=300, xmax=500))],
                body_text="본문",
            )
        ],
    )
    save_page_assets(hi_img, page, out_dir, raw_page_result=page, verification_summary=None)

    assert (articles_dir / "art_01_cms.json").exists()
    assert not (articles_dir / "article_01_cms.json").exists()
    assert not (out_dir / "article_article_01.txt").exists()
    assert not (out_dir / "ad_old.jpg").exists()
    assert not (out_dir / "verification_summary.json").exists()

    with Image.open(out_dir / "debug_overlay.jpg") as ov:
        assert max(ov.size) <= 2200


def test_captions_in_txt_md_manifest_and_single_asset_recrop_delete(tmp_path: Path):
    from gp_newspaper_ocr.extractor.image_utils import (
        delete_single_visual_asset,
        format_article_md,
        format_article_txt,
        recrop_single_visual_asset,
        save_page_text_assets,
    )

    page_img = Image.new("RGB", (1000, 1400), color=(250, 248, 242))
    out_dir = tmp_path / "1983-04-12_p01"
    page = PageLayoutResult(
        issue_date="1983-04-12",
        issue_number="제20호",
        masthead="안동대신문",
        page_num=1,
        articles=[
            Article(
                id="art_01",
                headline="캠퍼스 식목 행사",
                body_text="교내 식목 행사가 성황리에 열렸다.",
                attached_image_ids=["img_01", "img_02"],
            )
        ],
        visual_assets=[
            ImageAsset(
                id="img_01",
                asset_type="photo",
                shape_type="rectangle",
                box=Box(ymin=100, xmin=100, ymax=350, xmax=450),
                caption="◀ 식목 행사에 참여한 학생들",
            ),
            ImageAsset(
                id="img_02",
                asset_type="illustration",
                shape_type="rectangle",
                box=Box(ymin=450, xmin=100, ymax=650, xmax=350),
                caption="기념 식수 안내도",
            ),
        ],
    )
    save_page_assets(page_img, page, out_dir, auto_trim_text=False)

    txt = format_article_txt(page.articles[0], page)
    md = format_article_md(page.articles[0], page)
    assert "[첨부 사진 및 캡션]" in txt
    assert "◀ 식목 행사에 참여한 학생들" in txt
    assert "### 📷 첨부 사진 및 캡션" in md
    assert "기념 식수 안내도" in md

    manifest_p = out_dir / "visual_assets" / "captions_manifest.json"
    cap_txt_p = out_dir / "visual_assets" / "captions.txt"
    assert manifest_p.is_file() and cap_txt_p.is_file()
    manifest_data = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert manifest_data["asset_count"] == 2
    assert manifest_data["assets"][0]["caption"] == "◀ 식목 행사에 참여한 학생들"

    # 형제 시각 자산(img_02) 보존 여부 검증을 위해 sentinel 마커 저장
    sibling_file = out_dir / "visual_assets" / "img_02_illustration.jpg"
    sentinel_bytes = b"PRESERVED_SIBLING_BYTES"
    sibling_file.write_bytes(sentinel_bytes)

    updated_va1 = page.visual_assets[0].model_copy(
        update={
            "caption": "◀ 수정된 식목 행사 캡션",
            "box": Box(ymin=110, xmin=110, ymax=340, xmax=440),
        }
    )
    updated_page = page.model_copy(update={"visual_assets": [updated_va1, page.visual_assets[1]]})
    recrop_single_visual_asset(page_img, updated_page, "img_01", out_dir)
    assert sibling_file.read_bytes() == sentinel_bytes  # 형제 파일 훼손 없어야 함
    assert "◀ 수정된 식목 행사 캡션" in manifest_p.read_text(encoding="utf-8")

    # img_01만 삭제 시 img_02는 남아 있고 attached_image_ids에서 img_01만 제거됨
    del_res = delete_single_visual_asset(updated_page, "img_01", out_dir, image=page_img)
    assert sibling_file.exists() and sibling_file.read_bytes() == sentinel_bytes
    assert not (out_dir / "visual_assets" / "img_01_photo.jpg").exists()
    assert not (out_dir / "img_01.jpg").exists()
    assert del_res["page_result"].articles[0].attached_image_ids == ["img_02"]
    save_page_text_assets(del_res["page_result"], out_dir)
    assert json.loads(manifest_p.read_text(encoding="utf-8"))["asset_count"] == 1



