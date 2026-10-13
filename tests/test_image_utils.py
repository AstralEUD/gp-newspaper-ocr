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


