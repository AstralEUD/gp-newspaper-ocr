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


def test_yellowed_paper_adaptive_bleed_and_wide_skew():
    from gp_newspaper_ocr.extractor.preprocessor import attenuate_bleed_through

    # 1. 3.5도 기울어진 스캔본 추정 (max_angle=5.0 확장 검증)
    tilted_wide = create_synthetic_newspaper_page(skew_deg=-3.5)
    detected = estimate_skew_angle(tilted_wide)
    assert abs(detected - 3.5) <= 0.3

    # 2. 황변된 신문지 배경 (215, 208, 190)에서 적응형 비침 필터 동작 검증
    yellow_img = Image.new("RGB", (200, 200), color=(215, 208, 190))
    draw = ImageDraw.Draw(yellow_img)
    draw.rectangle([40, 40, 120, 60], fill=(30, 30, 30))  # 진한 본문 잉크 보존
    cleaned = attenuate_bleed_through(yellow_img)
    arr = np.array(cleaned)
    # 배경은 215보다 밝아졌지만 잉크 영역(50, 50)은 어둡게 보존됨
    assert arr[10, 10].mean() > 215
    assert arr[50, 50].mean() < 60


def test_normalize_illumination_reduces_gutter_shadow():
    from gp_newspaper_ocr.extractor.preprocessor import normalize_illumination

    # 좌우 밝은(235) 신문지에 중앙 접힘선(Gutter) 음영(130) + 검은 활자 잉크(20) 합성
    w, h = 400, 400
    arr = np.full((h, w, 3), 235, dtype=np.uint8)
    for x in range(150, 250):
        shade = 130 + int(105 * abs(x - 200) / 50.0)
        arr[:, x, :] = shade
    arr[180:200, 190:210, :] = 20  # 어두운 중앙 활자

    shadow_img = Image.fromarray(arr)
    flat_img = normalize_illumination(shadow_img, blur_radius_ratio=0.025, strength=0.80)
    assert flat_img.size == shadow_img.size

    flat_arr = np.asarray(flat_img, dtype=np.float32)
    # 배경 밝기 편차가 크게 완화되면서도 잉크 영역은 어둡게 보존됨
    bg_before = float(arr[40, 200].mean() - arr[40, 20].mean())
    bg_after = float(flat_arr[40, 200].mean() - flat_arr[40, 20].mean())
    assert abs(bg_after) < abs(bg_before) * 0.5
    assert float(flat_arr[190, 200].mean()) < 70.0


def _create_vertical_page_with_photo(skew_deg: float = 0.0) -> Image.Image:
    w, h = 900, 1300
    img = Image.new("RGB", (w, h), color=(245, 240, 225))
    draw = ImageDraw.Draw(img)
    # 세로쓰기 열과 단 구분 가로 괘선
    for y_band in (150, 550, 920):
        draw.line([(80, y_band), (820, y_band)], fill=(35, 35, 35), width=4)
        for x in range(110, 810, 20):
            draw.line([(x, y_band + 20), (x, y_band + 260)], fill=(45, 45, 45), width=3)
    # 오탐 유발 비대칭 대형 흑백 사진 블록
    draw.rectangle([120, 200, 380, 460], fill=(50, 50, 50))
    if abs(skew_deg) > 0.01:
        img = img.rotate(skew_deg, resample=Image.Resampling.BICUBIC, fillcolor=(245, 240, 225))
    return img


def test_estimate_skew_angle_vertical_with_dark_photo_block():
    straight = _create_vertical_page_with_photo(skew_deg=0.0)
    assert abs(estimate_skew_angle(straight)) <= 0.1

    tilted = _create_vertical_page_with_photo(skew_deg=-2.0)
    detected = estimate_skew_angle(tilted)
    assert abs(detected - 2.0) <= 0.25



