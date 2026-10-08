from __future__ import annotations

from typing import Tuple
from PIL import Image, ImageEnhance, ImageOps
import numpy as np


def enhance_scan_contrast(
    image: Image.Image,
    contrast_factor: float = 1.35,
    sharpness_factor: float = 1.2,
) -> Image.Image:
    """
    오래된 신문 스캔본의 흐릿한 인쇄 잉크 대비를 높이고 선명도를 개선합니다.
    """
    # 1. 대비(Contrast) 향상
    enhancer = ImageEnhance.Contrast(image)
    enhanced = enhancer.enhance(contrast_factor)

    # 2. 선명도(Sharpness) 보정
    sharp_enhancer = ImageEnhance.Sharpness(enhanced)
    sharpened = sharp_enhancer.enhance(sharpness_factor)

    return sharpened


def attenuate_bleed_through(
    image: Image.Image,
    high_threshold: int = 215,
) -> Image.Image:
    """
    얇은 신문지로 인해 뒷면 인쇄 텍스트가 비치는(Bleed-through) 잔상 노이즈를 감쇠합니다.
    밝은 회색 영역을 지면 바탕색(흰색/연미색)으로 부드럽게 밀어올립니다.
    """
    img_rgb = image.convert("RGB")
    arr = np.array(img_rgb, dtype=np.float32)

    # 지면 배경에 가까운 밝은 영역(high_threshold 초과)의 밝기 보정
    # 뒷면 비침 텍스트는 대체로 옅은 회색(180~225)으로 나타남
    mask = (arr > high_threshold)
    arr[mask] = 255.0 - (255.0 - arr[mask]) * 0.4

    result_arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(result_arr)


def estimate_skew_angle(
    image: Image.Image,
    max_angle: float = 3.0,
    coarse_step: float = 0.5,
    fine_step: float = 0.05,
) -> float:
    """
    수평 투영 프로파일 분산(Horizontal Projection Variance)을 기반으로
    신문 지면의 비뚤어진 각도(-max_angle ~ +max_angle)를 초고속(15~30ms)으로 추정합니다.
    
    인쇄된 신문 텍스트 행은 수평으로 정렬될 때 행 단위 픽셀 합의 분산이 최대가 됩니다.
    반환값은 수평으로 바로잡기 위해 회전해야 하는 보정 각도(도, Degree)입니다.
    """
    # 1. 고속 연산을 위한 축소 썸네일 생성 및 그레이스케일 변환
    thumb = image.convert("L").resize((400, 560), Image.Resampling.BILINEAR)
    w, h = thumb.size

    # 2. 스캐너 프레임이나 외곽 검은 테두리로 인한 왜곡 방지를 위해 내부 84% 영역 크롭
    margin_x = int(w * 0.08)
    margin_y = int(h * 0.08)
    crop = thumb.crop((margin_x, margin_y, w - margin_x, h - margin_y))

    # 3. 1차 대략 탐색 (Coarse Search): -3.0° ~ +3.0° (0.5° 간격)
    num_coarse = int(round(2 * max_angle / coarse_step)) + 1
    coarse_angles = np.linspace(-max_angle, max_angle, num_coarse)

    best_angle = 0.0
    best_score = -1.0

    for ang in coarse_angles:
        r = crop.rotate(ang, resample=Image.Resampling.BILINEAR, fillcolor=255)
        # 활자(어두운 잉크)를 높은 값으로 반전
        arr = 255.0 - np.array(r, dtype=np.float32)
        score = float(np.var(np.sum(arr, axis=1)))
        if score > best_score:
            best_score = score
            best_angle = float(ang)

    # 4. 2차 정밀 탐색 (Fine Search): 최적각 주변 ±0.4° (0.05° 정밀 간격)
    fine_range = min(0.4, coarse_step)
    num_fine = int(round(2 * fine_range / fine_step)) + 1
    fine_angles = np.linspace(best_angle - fine_range, best_angle + fine_range, num_fine)

    for ang in fine_angles:
        r = crop.rotate(ang, resample=Image.Resampling.BILINEAR, fillcolor=255)
        arr = 255.0 - np.array(r, dtype=np.float32)
        score = float(np.var(np.sum(arr, axis=1)))
        if score > best_score:
            best_score = score
            best_angle = float(ang)

    return round(best_angle, 2)


def deskew_newspaper_page(
    image: Image.Image,
    min_angle_threshold: float = 0.1,
) -> Tuple[Image.Image, float]:
    """
    신문 지면의 기울기를 감지하고 수평(0.0도)으로 자동 보정합니다.
    기울기가 min_angle_threshold 미만이면 원본 화질 유지를 위해 회전을 생략합니다.
    """
    angle = estimate_skew_angle(image)
    if abs(angle) < min_angle_threshold:
        return image, 0.0

    # 신문 지면 여백(흰색 바탕)으로 채우면서 고화질 Bicubic 회전
    deskewed = image.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=False,
        fillcolor=(255, 255, 255),
    )
    return deskewed, angle


def preprocess_newspaper_page(
    image: Image.Image,
    apply_deskew: bool = True,
    apply_contrast: bool = True,
    apply_bleed_filter: bool = True,
) -> Image.Image:
    """
    신문 지면 이미지의 종합 사전 전처리 파이프라인.
    1. 수평 기울기 자동 보정 (Auto-Deskewing)
    2. 뒷면 인쇄 비침 잔상 노이즈 감쇠 (Bleed-through attenuation)
    3. 인쇄 잉크 대비 및 선명도 향상 (Contrast & Sharpness enhancement)
    """
    result = image
    if apply_deskew:
        result, _ = deskew_newspaper_page(result)
    if apply_bleed_filter:
        result = attenuate_bleed_through(result)
    if apply_contrast:
        result = enhance_scan_contrast(result)
    return result
