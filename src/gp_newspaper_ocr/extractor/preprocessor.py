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


def preprocess_newspaper_page(
    image: Image.Image,
    apply_contrast: bool = True,
    apply_bleed_filter: bool = True,
) -> Image.Image:
    """
    신문 지면 이미지의 종합 사전 전처리 파이프라인.
    """
    result = image
    if apply_bleed_filter:
        result = attenuate_bleed_through(result)
    if apply_contrast:
        result = enhance_scan_contrast(result)
    return result
