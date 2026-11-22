"""
학술대회 발표 및 논문용 단계별 파이프라인 시각화/결과물 정리 스크립트.

각 처리 단계(원본 -> 고주파 잉크 투영 수평 보정 -> VLM 인식용 보정 스트림 ->
레이아웃 그라운딩 -> 적응형 정밀 크롭 및 재독해 -> 최종 아카이브 자산 추출)의
실제 입출력 이미지를 `docs/conference_figures/<page_id>/` 아래에 정리합니다.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gp_newspaper_ocr.engine.gemini_client import (
    _crop_visual_for_caption,
    _resize_for_grounding,
    crop_article_for_verbatim_ocr,
    crop_article_segments,
)
from gp_newspaper_ocr.extractor.image_utils import render_layout_overlay
from gp_newspaper_ocr.extractor.preprocessor import (
    attenuate_bleed_through,
    deskew_newspaper_page,
    enhance_scan_contrast,
    estimate_skew_angle,
    normalize_illumination,
)
from gp_newspaper_ocr.models.schemas import PageLayoutResult


ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "docs" / "conference_figures"

TARGETS: List[Tuple[str, Path]] = [
    (
        "1979-07-24_p03",
        ROOT / "data/input/PDF/1~400호 PDF/001~100호/1979.07.24(2호)/3면.jpg",
    ),
    (
        "1979-05-28_p01",
        ROOT / "data/input/PDF/1~400호 PDF/001~100호/1979.05.28(1호)/1면.jpg",
    ),
]


def _load_font(size: int = 24) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for path in (
        "C:/Windows/Fonts/malgun.ttf",
        "C:/Windows/Fonts/gulim.ttc",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _build_hf_ink_map_figure(raw_img: Image.Image, angle: float) -> Image.Image:
    """고주파 잉크 투영 수평 보정에 사용되는 반전 잉크 맵과 안전 내접 크롭 영역을 시각화합니다."""
    orig_w, orig_h = raw_img.size
    target_w = 500
    target_h = max(200, min(800, int(round(target_w * orig_h / max(1, orig_w)))))
    thumb = raw_img.convert("L").resize((target_w, target_h), Image.Resampling.BILINEAR)
    w, h = thumb.size

    arr_t = np.asarray(thumb, dtype=np.float32)
    bg = float(np.median(arr_t))
    ink = np.clip(bg - arr_t, 0.0, 255.0).astype(np.uint8)

    mx = int(w * 0.14)
    my = int(h * 0.14)
    if (w - 2 * mx) < 32 or (h - 2 * my) < 32:
        mx = int(w * 0.08)
        my = int(h * 0.08)

    vis = Image.fromarray(ink).convert("RGB").resize((1000, int(round(1000 * h / w))), Image.Resampling.NEAREST)
    sx = vis.width / w
    sy = vis.height / h
    draw = ImageDraw.Draw(vis)
    rect = (int(mx * sx), int(my * sy), int((w - mx) * sx), int((h - my) * sy))
    draw.rectangle(rect, outline=(0, 220, 120), width=4)

    font = _load_font(26)
    label = f"Inscribed Crop (14% margin) | Estimated Skew: {angle:+.2f} deg"
    draw.rectangle((rect[0], max(0, rect[1] - 38), rect[0] + 640, rect[1]), fill=(0, 160, 90))
    draw.text((rect[0] + 10, max(2, rect[1] - 34)), label, fill=(255, 255, 255), font=font)
    return vis


def _build_before_after_grid(raw_img: Image.Image, deskewed_img: Image.Image, angle: float) -> Image.Image:
    """수평 보정 전/후 비교 이미지에 수평·수직 기준선을 오버레이합니다."""
    target_h = 1600
    scale = target_h / raw_img.height
    tw = int(round(raw_img.width * scale))

    left = raw_img.convert("RGB").resize((tw, target_h), Image.Resampling.LANCZOS)
    right = deskewed_img.convert("RGB").resize((tw, target_h), Image.Resampling.LANCZOS)

    for im in (left, right):
        d = ImageDraw.Draw(im)
        for frac in (0.2, 0.4, 0.6, 0.8):
            y = int(target_h * frac)
            d.line([(0, y), (tw, y)], fill=(255, 60, 60), width=2)
        for frac in (0.25, 0.5, 0.75):
            x = int(tw * frac)
            d.line([(x, 0), (x, target_h)], fill=(60, 140, 255), width=2)

    gap = 24
    canvas = Image.new("RGB", (tw * 2 + gap, target_h + 64), (245, 245, 245))
    canvas.paste(left, (0, 64))
    canvas.paste(right, (tw + gap, 64))

    draw = ImageDraw.Draw(canvas)
    font = _load_font(30)
    draw.text((20, 16), "Before: Raw Scan (0.00 deg)", fill=(30, 30, 30), font=font)
    draw.text((tw + gap + 20, 16), f"After: HF Ink Projection Deskew ({angle:+.2f} deg)", fill=(10, 110, 50), font=font)
    return canvas


def _build_stream_zoom_comparison(archive_base: Image.Image, vlm_img: Image.Image) -> Image.Image:
    """아카이브 원본 vs VLM 인식용 보정 스트림의 1:1 디테일 확대 비교 이미지를 생성합니다."""
    w, h = archive_base.size
    crop_box = (int(w * 0.25), int(h * 0.30), int(w * 0.25) + 900, int(h * 0.30) + 1100)
    c_raw = archive_base.convert("RGB").crop(crop_box)
    c_vlm = vlm_img.convert("RGB").crop(crop_box)

    gap = 20
    canvas = Image.new("RGB", (c_raw.width * 2 + gap, c_raw.height + 56), (250, 250, 250))
    canvas.paste(c_raw, (0, 56))
    canvas.paste(c_vlm, (c_raw.width + gap, 56))

    draw = ImageDraw.Draw(canvas)
    font = _load_font(26)
    draw.text((16, 14), "Archive Base (Deskewed Only)", fill=(40, 40, 40), font=font)
    draw.text((c_raw.width + gap + 16, 14), "VLM Stream (Illum + Bleed + Contrast)", fill=(10, 90, 160), font=font)
    return canvas


def process_page(page_id: str, raw_path: Path) -> dict:
    page_out = OUT_ROOT / page_id
    crop_dir = page_out / "05_adaptive_crop_reocr"
    assets_dir = page_out / "06_final_extracted_assets"
    crop_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    meta_path = ROOT / "output_dataset" / page_id / "page_meta.json"
    page_result = PageLayoutResult.model_validate_json(meta_path.read_text(encoding="utf-8"))

    raw_img = Image.open(raw_path).convert("RGB")
    raw_img.save(page_out / "01_raw_input.jpg", quality=92)

    # Stage 2: 고주파 잉크 투영 수평 보정
    angle = estimate_skew_angle(raw_img)
    archive_base, applied_angle = deskew_newspaper_page(raw_img)
    _build_hf_ink_map_figure(raw_img, angle).save(page_out / "02a_hf_ink_projection_map.png")
    archive_base.save(page_out / "02b_deskewed_archive_base.jpg", quality=92)
    _build_before_after_grid(raw_img, archive_base, applied_angle).save(
        page_out / "02c_deskew_before_after_grid.jpg", quality=90
    )

    # Stage 3: VLM 인식용 보정 스트림
    step1_illum = normalize_illumination(archive_base)
    step1_illum.save(page_out / "03a_vlm_illumination_norm.jpg", quality=92)

    step2_bleed = attenuate_bleed_through(step1_illum)
    step2_bleed.save(page_out / "03b_vlm_bleed_through_attenuated.jpg", quality=92)

    vlm_final = enhance_scan_contrast(step2_bleed)
    vlm_final.save(page_out / "03c_vlm_enhanced_final.jpg", quality=92)

    _build_stream_zoom_comparison(archive_base, vlm_final).save(
        page_out / "03d_vlm_stream_zoom_comparison.jpg", quality=92
    )

    # Stage 4: 그라운딩 입력 & 그라운딩 결과 오버레이
    grounding_input = _resize_for_grounding(vlm_final, 1600)
    grounding_input.save(page_out / "04a_grounding_input_resized.jpg", quality=92)

    overlay_img = render_layout_overlay(vlm_final, page_result)
    overlay_img.save(page_out / "04b_grounding_layout_overlay.jpg", quality=92)

    # Stage 5: 적응형 정밀 크롭 & 재독해 입력 이미지
    sorted_arts = sorted(
        page_result.articles,
        key=lambda a: (len(a.layout_segments), len(a.body_text or "")),
        reverse=True,
    )
    selected_arts = sorted_arts[:3]
    crop_summary: List[str] = []
    for art in selected_arts:
        segs = [s.box for s in sorted(art.layout_segments, key=lambda s: s.seq) if s.box is not None]
        tiles = crop_article_for_verbatim_ocr(
            vlm_final, segs, text_direction=art.text_direction or "vertical"
        )
        for idx, tile in enumerate(tiles, start=1):
            tile.save(crop_dir / f"{art.id}_tile_{idx:02d}.jpg", quality=92)
        merged = crop_article_segments(vlm_final, art, merge_vertical=True)
        for idx, m_img in enumerate(merged, start=1):
            m_img.save(crop_dir / f"{art.id}_merged_{idx:02d}.jpg", quality=92)
        crop_summary.append(f"{art.id} (segs={len(segs)}, tiles={len(tiles)})")

    if page_result.visual_assets:
        va = page_result.visual_assets[0]
        cap_crop = _crop_visual_for_caption(vlm_final, va.box)
        if cap_crop is not None:
            cap_crop.save(crop_dir / f"caption_crop_{va.id}.jpg", quality=92)

    # Stage 6: 최종 아카이브 추출 자산 (시각 자산 + 독립 콘텐츠)
    src_out = ROOT / "output_dataset" / page_id
    for folder_name in ("visual_assets", "standalone"):
        sub_src = src_out / folder_name
        if sub_src.exists():
            for f in sorted(sub_src.glob("*.jpg"))[:6]:
                shutil.copy2(f, assets_dir / f"{folder_name}_{f.name}")

    return {
        "page_id": page_id,
        "raw_size": raw_img.size,
        "grounding_size": grounding_input.size,
        "estimated_angle": angle,
        "applied_angle": applied_angle,
        "articles": len(page_result.articles),
        "visual_assets": len(page_result.visual_assets),
        "standalone": len(page_result.standalone_contents),
        "crop_examples": crop_summary,
    }


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    results = []
    for page_id, raw_path in TARGETS:
        if not raw_path.exists():
            print(f"[SKIP] Missing raw image: {raw_path}")
            continue
        info = process_page(page_id, raw_path)
        results.append(info)
        print(f"[DONE] {page_id}: {info}")
    (OUT_ROOT / "summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
