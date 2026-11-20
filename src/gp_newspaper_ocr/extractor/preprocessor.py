from __future__ import annotations

from typing import Optional, Tuple, Union
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import numpy as np


def normalize_illumination(
    image: Image.Image,
    blur_radius_ratio: float = 0.035,
    strength: float = 0.65,
) -> Image.Image:
    """
    2면 펼침 접힘선(Gutter) 음영이나 스캐너의 불균일 조명을 국소 배경 추정을 통해 평탄화합니다.
    원본 대비를 급격히 훼손하지 않고 어두운 그림자 영역의 가독성만 선택적으로 복원합니다.
    """
    img_rgb = image if image.mode == "RGB" else image.convert("RGB")
    w, h = img_rgb.size
    if w < 16 or h < 16:
        return img_rgb

    small_w = max(32, min(900, w // 4))
    small_h = max(32, min(1200, h // 4))
    small_gray = img_rgb.convert("L").resize((small_w, small_h), Image.Resampling.BILINEAR)
    # 얇은 활자 획(1~2px)만 억제하고 지면 음영 골짜기(Gutter)는 최대한 보존
    paper_est = small_gray.filter(ImageFilter.MaxFilter(size=3))
    radius = max(2, int(round(min(small_w, small_h) * blur_radius_ratio)))
    bg_small = paper_est.filter(ImageFilter.GaussianBlur(radius=radius))
    bg_full = np.asarray(bg_small.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)

    target_bg = float(np.clip(np.percentile(bg_full[::4, ::4], 88), 175.0, 238.0))
    arr = np.asarray(img_rgb, dtype=np.float32)
    gain = np.clip((target_bg / np.maximum(bg_full, 45.0))[:, :, None], 0.92, 1.85)
    blended_gain = 1.0 + float(strength) * (gain - 1.0)
    out_arr = np.clip(arr * blended_gain, 0, 255).astype(np.uint8)
    return Image.fromarray(out_arr)


def _estimate_border_fill_color(image: Image.Image) -> Union[int, Tuple[int, ...]]:
    """회전 여백 채우기에 사용할 지면 외곽 테두리 중앙값을 계산합니다."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
        return int(np.median(border))
    border = np.vstack([arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]])
    med = np.median(border, axis=0)
    return tuple(int(v) for v in med)


def enhance_scan_contrast(
    image: Image.Image,
    contrast_factor: float = 1.14,
    sharpness_factor: float = 1.12,
) -> Image.Image:
    """
    오래된 신문 스캔본의 흐릿한 인쇄 잉크 대비를 높이고 선명도를 개선합니다.
    단 구분 괘선과 흑백 사진 경계가 백색 포화로 소실되지 않도록 보수적으로 보정합니다.
    """
    gray_small = np.asarray(image.convert("L"), dtype=np.float32)[::4, ::4]
    gray_std = float(np.std(gray_small))
    eff_contrast = max(contrast_factor, 1.24) if gray_std < 28.0 else contrast_factor

    # 1. 대비(Contrast) 향상
    enhancer = ImageEnhance.Contrast(image)
    enhanced = enhancer.enhance(eff_contrast)

    # 2. 선명도(Sharpness) 보정
    sharp_enhancer = ImageEnhance.Sharpness(enhanced)
    sharpened = sharp_enhancer.enhance(sharpness_factor)

    return sharpened


def attenuate_bleed_through(
    image: Image.Image,
    high_threshold: Optional[int] = None,
) -> Image.Image:
    """
    얇은 신문지로 인해 뒷면 인쇄 텍스트가 비치는(Bleed-through) 잔상 노이즈를 감쇠합니다.
    high_threshold가 None이면 지면의 황변 정도(92백분위수 휘도)에 맞춰 임계값을 적응형으로 추정합니다.
    (단 구분 얇은 괘선과 흑백 사진 테두리가 증발하지 않도록 배경 직전 휘도만 완만하게 감쇠)
    """
    img_rgb = image if image.mode == "RGB" else image.convert("RGB")
    arr = np.array(img_rgb, dtype=np.float32)

    # 휘도(Luminance) 기준으로 지면 배경/비침 잔상 영역을 판별하여 채널별 색번짐 방지
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    if high_threshold is None:
        bg_luma = float(np.percentile(luma[::4, ::4], 92))
        eff_threshold = int(np.clip(bg_luma - 8.0, 180.0, 236.0))
    else:
        eff_threshold = high_threshold

    mask = luma > eff_threshold
    if np.any(mask):
        arr[mask] = 255.0 - (255.0 - arr[mask]) * 0.60

    result_arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(result_arr)


def estimate_skew_angle(
    image: Image.Image,
    max_angle: float = 5.0,
    coarse_step: float = 0.25,
    fine_step: float = 0.05,
) -> float:
    """
    내접 영역 기반 고주파 잉크 투영 차분 에너지(High-Frequency Ink Projection Diff)로
    신문 지면의 비뚤어진 각도(-max_angle ~ +max_angle)를 추정합니다.
    - 배경 대비 반전 잉크 맵 및 ±max_angle 회전에도 안전하게 내접한 내부 크롭으로 여백 삼각형·사진 블록 왜곡 차단
    - 수평/세로 투영 1차 차분 제곱 평균을 합산해 세로쓰기·가로쓰기 혼합 지면 모두에서 정밀 동작
    """
    orig_w, orig_h = image.size
    target_w = 500
    target_h = max(200, min(800, int(round(target_w * orig_h / max(1, orig_w)))))
    thumb = image.convert("L").resize((target_w, target_h), Image.Resampling.BILINEAR)
    w, h = thumb.size

    # 배경 중앙값 대비 잉크 강도 추출 (큰 흑백 사진·불균일 조명의 저주파 편향 억제)
    arr_t = np.asarray(thumb, dtype=np.float32)
    bg = float(np.median(arr_t))
    ink = np.clip(bg - arr_t, 0.0, 255.0).astype(np.uint8)
    ink_img = Image.fromarray(ink)

    # ±max_angle(5도: sin 5° ≈ 0.087) 회전 시에도 외곽 회전 삼각형이 침범하지 않는 안전 내접 크롭
    mx = int(w * 0.14)
    my = int(h * 0.14)
    if (w - 2 * mx) < 32 or (h - 2 * my) < 32:
        mx = int(w * 0.08)
        my = int(h * 0.08)

    def _hf_score(angle: float) -> float:
        r = (
            ink_img
            if abs(angle) < 1e-4
            else ink_img.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0)
        )
        sub = np.asarray(r.crop((mx, my, w - mx, h - my)), dtype=np.float32)
        ph = np.sum(sub, axis=1)
        pv = np.sum(sub, axis=0)
        dh = float(np.mean(np.diff(ph) ** 2)) if len(ph) > 1 else 0.0
        dv = float(np.mean(np.diff(pv) ** 2)) if len(pv) > 1 else 0.0
        return dh + dv

    score_at_zero = _hf_score(0.0)

    # 1. 대략 탐색 (Coarse Search)
    num_coarse = int(round(2 * max_angle / coarse_step)) + 1
    coarse_angles = np.linspace(-max_angle, max_angle, num_coarse)
    best_angle = 0.0
    best_score = score_at_zero

    for ang in coarse_angles:
        if abs(ang) < 1e-4:
            continue
        score = _hf_score(float(ang))
        if score > best_score:
            best_score = score
            best_angle = float(ang)

    # 경계 포화(Boundary Saturation) 체크
    if abs(best_angle) >= max_angle - 1e-3:
        return 0.0

    # 최소 개선도(Peak Prominence) 체크: 0도 대비 12% 미만 개선 시 회전 생략
    if score_at_zero > 0 and (best_score / score_at_zero) < 1.12:
        return 0.0

    # 2. 정밀 탐색 (Fine Search)
    fine_range = min(0.3, coarse_step)
    num_fine = int(round(2 * fine_range / fine_step)) + 1
    fine_angles = np.linspace(best_angle - fine_range, best_angle + fine_range, num_fine)

    refined_angle = best_angle
    for ang in fine_angles:
        score = _hf_score(float(ang))
        if score > best_score:
            best_score = score
            refined_angle = float(ang)

    return round(refined_angle, 2)


def deskew_newspaper_page(
    image: Image.Image,
    min_angle_threshold: float = 0.1,
    expand: bool = False,
) -> Tuple[Image.Image, float]:
    """
    신문 지면의 기울기를 감지하고 수평(0.0도)으로 자동 보정합니다.
    기울기가 min_angle_threshold 미만이면 원본 화질 유지를 위해 회전을 생략합니다.
    """
    angle = estimate_skew_angle(image)
    if abs(angle) < min_angle_threshold:
        return image, 0.0

    fill_col = _estimate_border_fill_color(image)
    deskewed = image.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=expand,
        fillcolor=fill_col,
    )
    return deskewed, angle


def preprocess_newspaper_page(
    image: Image.Image,
    apply_deskew: bool = True,
    apply_illumination_norm: bool = True,
    apply_contrast: bool = True,
    apply_bleed_filter: bool = True,
) -> Image.Image:
    """
    신문 지면 이미지의 종합 사전 전처리 파이프라인.
    1. 수평 기울기 자동 보정 (Auto-Deskewing)
    2. 국소 배경 조명·접힘선 음영 정규화 (Illumination normalization)
    3. 뒷면 인쇄 비침 잔상 노이즈 감쇠 (Bleed-through attenuation)
    4. 인쇄 잉크 대비 및 선명도 향상 (Contrast & Sharpness enhancement)
    """
    result = image
    if apply_deskew:
        result, _ = deskew_newspaper_page(result)
    if apply_illumination_norm:
        result = normalize_illumination(result)
    if apply_bleed_filter:
        result = attenuate_bleed_through(result)
    if apply_contrast:
        result = enhance_scan_contrast(result)
    return result


def preprocess_for_ocr_and_archive(
    image: Image.Image,
    apply_deskew: bool = True,
    apply_illumination_norm: bool = True,
    apply_contrast: bool = True,
    apply_bleed_filter: bool = True,
    is_digital_pdf: bool = False,
) -> Tuple[Image.Image, Image.Image, float]:
    """
    VLM 인식용 보정 이미지와 고품질 아카이브 원본 크롭용 베이스 이미지를 분리 생성합니다.

    - is_digital_pdf=True 인 현대 전자출판 PDF 지면은 회전·조명·비침 보정을 생략해 원본 픽셀 정밀도를 100% 보존합니다.
    - vlm_image: 수평 보정 + 완만한 음영 정규화 + 비침 필터 + 대비 향상 (괘선·사진 경계 보존)
    - archive_image: 수평 보정만 적용된 순수 원본 이미지 (사진/삽화/광고 크롭 시 인위적 대비/색조 왜곡 없는 보존 원본)
    - applied_angle: 적용된 회전 각도 (도 단위)
    """
    if is_digital_pdf:
        rgb = image if image.mode == "RGB" else image.convert("RGB")
        return rgb, rgb, 0.0

    applied_angle = 0.0
    if apply_deskew:
        archive_base, applied_angle = deskew_newspaper_page(image)
    else:
        archive_base = image

    vlm_image = archive_base
    if apply_illumination_norm:
        vlm_image = normalize_illumination(vlm_image)
    if apply_bleed_filter:
        vlm_image = attenuate_bleed_through(vlm_image)
    if apply_contrast:
        vlm_image = enhance_scan_contrast(vlm_image)

    return vlm_image, archive_base, applied_angle

