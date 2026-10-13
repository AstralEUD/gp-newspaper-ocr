import pytest
import numpy as np
from PIL import Image, ImageDraw
from gp_newspaper_ocr.extractor.preprocessor import (
    estimate_skew_angle,
    deskew_newspaper_page,
    preprocess_newspaper_page,
)


def create_synthetic_newspaper_page(width=800, height=1100, skew_deg=0.0) -> Image.Image:
    """합성 신문 텍스트 행 이미지를 생성하고 지정된 각도로 기울입니다."""
    img = Image.new("RGB", (width, height), color=(250, 248, 240))
    draw = ImageDraw.Draw(img)

    for y in range(80, height - 100, 22):
        for col in [80, 320, 560]:
            draw.line([(col, y), (col + 180, y)], fill=(25, 25, 25), width=5)

    if abs(skew_deg) > 0.01:
        # PIL rotate: 음수 각도는 시계방향 회전
        img = img.rotate(skew_deg, resample=Image.Resampling.BICUBIC, fillcolor=(250, 248, 240))
    return img


def test_estimate_skew_angle_straight():
    # 0.0도 똑바른 지면
    page = create_synthetic_newspaper_page(skew_deg=0.0)
    detected = estimate_skew_angle(page)
    assert abs(detected) <= 0.1


def test_estimate_skew_angle_tilted():
    # -1.5도 시계방향 기울임
    page = create_synthetic_newspaper_page(skew_deg=-1.5)
    detected = estimate_skew_angle(page)
    # 수평을 맞추기 위한 보정 각도는 +1.5도 근방이어야 함
    assert abs(detected - 1.5) <= 0.2


def test_deskew_newspaper_page():
    page = create_synthetic_newspaper_page(skew_deg=-1.8)
    deskewed, applied_angle = deskew_newspaper_page(page, min_angle_threshold=0.1)
    assert abs(applied_angle - 1.8) <= 0.2
    assert deskewed.size == page.size


def test_preprocess_newspaper_page_pipeline():
    page = create_synthetic_newspaper_page(skew_deg=-1.0)
    processed = preprocess_newspaper_page(page, apply_deskew=True, apply_contrast=True, apply_bleed_filter=True)
    assert processed.size == page.size
    assert isinstance(processed, Image.Image)


def test_preprocess_for_ocr_and_archive():
    from gp_newspaper_ocr.extractor.preprocessor import preprocess_for_ocr_and_archive
    page = create_synthetic_newspaper_page(skew_deg=-1.2)
    vlm_img, archive_img, angle = preprocess_for_ocr_and_archive(page, apply_deskew=True)
    assert abs(angle - 1.2) <= 0.2
    assert vlm_img.size == page.size
    assert archive_img.size == page.size
    # vlm_img has contrast and bleed filter applied, so it should differ from pure deskewed archive_img
    import numpy as np
    assert not np.array_equal(np.array(vlm_img), np.array(archive_img))

