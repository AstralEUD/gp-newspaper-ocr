import os
import shutil
import re
import json
import zipfile
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
import logging
import numpy as np
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)


def _link_or_copy(src: Path, dst: Path) -> None:
    """
    하드링크(os.link)를 우선 생성하여 디스크 중복 점유(3배 낭비)를 방지하고
    하드링크가 불가한 파일시스템 환경에서는 파일 복사로 안전하게 폴백합니다.
    """
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except Exception:
        try:
            shutil.copyfile(src, dst)
        except Exception as e:
            logger.debug(f"Failed to link or copy {src} to {dst}: {e}")


from gp_newspaper_ocr.models.schemas import (
    Point,
    Box,
    Article,
    ImageAsset,
    StandaloneContent,
    PageLayoutResult,
)


def sanitize_filename(name: str, max_len: int = 40) -> str:
    """파일명으로 사용 가능하도록 특수문자 제거 및 공백을 언더스코어로 치환합니다."""
    # 윈도우/리눅스 파일 시스템 금지 문자 제거
    cleaned = re.sub(r'[\\/*?:"<>|\[\]\(\)]', '', name)
    cleaned = re.sub(r'\s+', '_', cleaned).strip('_')
    if not cleaned:
        cleaned = "untitled"
    return cleaned[:max_len].strip('_')


def format_article_txt(article: Article, page_result: PageLayoutResult) -> str:
    """
    기사 메타데이터(호수, 발행일, 담당기자 등)와 본문을 표준 아카이브 양식으로 구조화하여 반환합니다.
    """
    lines = [
        "=" * 80,
        " [신문 기사 아카이브 레코드 (Newspaper Article Archive Record)]",
        "-" * 80,
        f" ■ 신문 제호     : {page_result.masthead or '미상'}",
        f" ■ 발행 일자     : {page_result.issue_date or '미상'}",
        f" ■ 발행 호수     : {page_result.issue_number or '미상'}",
        f" ■ 게재 면수     : {f'{page_result.page_num}면' if page_result.page_num else '미상'}",
        f" ■ 기사 식별 ID  : {article.id}",
        f" ■ 기사 분류     : {article.category or '일반 기사'}",
        f" ■ 기사 표제     : {article.headline}",
        f" ■ 기사 부제     : {article.subtitle or '없음'}",
        f" ■ 담당 기자     : {article.byline or '미상'}",
    ]

    # 지면 연결 정보
    if article.continuation and article.continuation.direction != "none":
        target = f"{article.continuation.target_page}면" if article.continuation.target_page else "타 면"
        note = f" (메모: {article.continuation.note})" if article.continuation.note else ""
        direction_kr = "이전 면에서 이어짐" if article.continuation.direction == "from_page" else "다음 면으로 계속"
        lines.append(f" ■ 지면 연결     : {direction_kr} -> 대상: {target}{note}")

    # 연계 시각 자산
    if article.attached_image_ids:
        attached_desc = []
        for img_id in article.attached_image_ids:
            found_asset = next((a for a in page_result.visual_assets if a.id == img_id), None)
            if found_asset:
                cap = f" - 캡션: '{found_asset.caption}'" if found_asset.caption else ""
                attached_desc.append(f"{img_id}({found_asset.asset_type}{cap})")
            else:
                attached_desc.append(img_id)
        lines.append(f" ■ 연계 시각자산 : {', '.join(attached_desc)}")

    # 레이아웃 형태 및 조판 방향
    num_segs = len(article.layout_segments)
    shape_desc = f"다중 블록 (L자형/계단형, {num_segs}개 영역)" if num_segs > 1 else f"단일 블록 ({num_segs}개 영역)"
    dir_desc = "세로쓰기 (종서)" if article.text_direction == "vertical" else "가로쓰기 (횡서)"
    lines.append(f" ■ 레이아웃 형태 : {shape_desc} / {dir_desc}")
    lines.append("=" * 80)
    lines.append("")
    lines.append("[기사 본문]")
    lines.append(article.body_text.strip())
    lines.append("")

    return "\n".join(lines)


def format_article_md(article: Article, page_result: PageLayoutResult) -> str:
    """마크다운(Markdown) 문서 형식으로 기사 레코드를 생성합니다."""
    dir_desc = "세로쓰기 (종서)" if article.text_direction == "vertical" else "가로쓰기 (횡서)"
    lines = [
        f"# {article.headline}",
        "",
    ]
    if article.subtitle:
        lines.append(f"> **{article.subtitle}**\n")

    lines.extend([
        "| 항목 | 메타데이터 내용 |",
        "| :--- | :--- |",
        f"| **신문 제호** | {page_result.masthead or '미상'} |",
        f"| **발행 일자** | {page_result.issue_date or '미상'} |",
        f"| **발행 호수** | {page_result.issue_number or '미상'} |",
        f"| **게재 면수** | {f'{page_result.page_num}면' if page_result.page_num else '미상'} |",
        f"| **기사 ID** | `{article.id}` |",
        f"| **기사 분류** | {article.category or '일반'} |",
        f"| **담당 기자** | {article.byline or '미상'} |",
        f"| **조판 방향** | {dir_desc} |",
    ])

    if article.continuation and article.continuation.direction != "none":
        lines.append(f"| **지면 연결** | {article.continuation.direction} (대상 {article.continuation.target_page}면) |")

    lines.extend([
        "",
        "---",
        "",
        "### 📰 기사 본문",
        "",
        article.body_text.strip(),
        "",
    ])

    return "\n".join(lines)


def format_page_transcript(page_result: PageLayoutResult) -> str:
    """지면 전체의 기사들을 읽기 순서대로 엮은 통합 전사 텍스트를 생성합니다."""
    lines = [
        "#" * 80,
        f"# [{page_result.masthead or '신문'}] {page_result.issue_date or ''} ({page_result.issue_number or ''}) {page_result.page_num or ''}면 종합 전사록",
        "#" * 80,
        "",
        "[기사 목차]",
    ]
    for idx, art in enumerate(page_result.articles, start=1):
        lines.append(f" {idx:02d}. [{art.category or '기사'}] {art.headline} ({art.byline or '기자 미상'})")

    lines.append("")
    lines.append("=" * 80)
    lines.append("")

    for idx, art in enumerate(page_result.articles, start=1):
        lines.append(f"--- [기사 #{idx:02d}] {art.headline} ---")
        lines.append(format_article_txt(art, page_result))
        lines.append("")

    return "\n".join(lines)


def create_page_zip(page_output_dir: Path) -> Path:
    """지면 산출물 디렉토리 전체를 하나의 압축 파일(ZIP)로 패키징합니다."""
    zip_path = page_output_dir.parent / f"{page_output_dir.name}_archive.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in page_output_dir.rglob("*"):
            if file.is_file() and file.suffix.lower() != ".zip":
                rel_path = file.relative_to(page_output_dir)
                zf.write(file, arcname=str(rel_path))
    return zip_path


def denormalize_box(
    box: Box,
    img_width: int,
    img_height: int,
    padding_ratio: float = 0.0,
) -> Tuple[int, int, int, int]:
    """0~1000 정규화된 박스 좌표를 이미지 픽셀 좌표 (left, top, right, bottom)로 변환합니다."""
    ymin = min(box.ymin, box.ymax)
    ymax = max(box.ymin, box.ymax)
    xmin = min(box.xmin, box.xmax)
    xmax = max(box.xmin, box.xmax)

    left = (xmin / 1000.0) * img_width
    top = (ymin / 1000.0) * img_height
    right = (xmax / 1000.0) * img_width
    bottom = (ymax / 1000.0) * img_height

    if padding_ratio > 0.0:
        width = right - left
        height = bottom - top
        pad_x = width * padding_ratio
        pad_y = height * padding_ratio
        left -= pad_x
        right += pad_x
        top -= pad_y
        bottom += pad_y

    left_px = max(0, min(int(round(left)), img_width - 1))
    top_px = max(0, min(int(round(top)), img_height - 1))
    right_px = max(left_px + 1, min(int(round(right)), img_width))
    bottom_px = max(top_px + 1, min(int(round(bottom)), img_height))

    return left_px, top_px, right_px, bottom_px


def denormalize_polygon(
    polygon: List[Point],
    img_width: int,
    img_height: int,
) -> List[Tuple[int, int]]:
    """0~1000 정규화된 다각형 포인트들을 원본 이미지 픽셀 좌표 리스트로 변환합니다."""
    pts: List[Tuple[int, int]] = []
    for pt in polygon:
        x_px = max(0, min(int(round((pt.x / 1000.0) * img_width)), img_width - 1))
        y_px = max(0, min(int(round((pt.y / 1000.0) * img_height)), img_height - 1))
        pts.append((x_px, y_px))
    return pts


def trim_visual_asset_borders(img: Image.Image) -> Image.Image:
    """
    크롭된 시각 자산(사진/삽화)의 외곽에 묻어있는 신문 캡션 텍스트(▲ ▷ 등),
    본문 세로쓰기 활자 부스러기, 또는 불필요한 신문지 바탕 여백을 컴퓨터 비전 기반으로 정밀 자동 정제합니다.
    """
    arr = np.array(img.convert("L"))
    h, w = arr.shape
    if h < 50 or w < 50:
        return img

    top_cut = 0
    bottom_cut = h
    left_cut = 0
    right_cut = w

    dark_rows = np.array([(arr[r, :] < 135).mean() for r in range(h)])
    mean_rows = np.array([arr[r, :].mean() for r in range(h)])
    std_rows = np.array([arr[r, :].std() for r in range(h)])

    # [1] 하단 텍스트(캡션) 및 신문 여백 밴드 감지 (하단 40% 탐색)
    search_limit_b = int(h * 0.55)
    bottom_is_text_or_margin = (mean_rows[-10:].mean() > 175.0) or (dark_rows[-10:].mean() < 0.12)
    if bottom_is_text_or_margin:
        for r in range(h - 1, search_limit_b, -1):
            if (dark_rows[r] > 0.22 and mean_rows[r] < 165.0) or (std_rows[r] > 35.0 and mean_rows[r] < 165.0):
                bottom_cut = min(h, r + 2)
                break

    # [2] 상단 텍스트 침범 감지 (상단 35% 탐색)
    search_limit_t = int(h * 0.35)
    top_is_text_or_margin = (mean_rows[:10].mean() > 175.0) or (dark_rows[:10].mean() < 0.12)
    if top_is_text_or_margin:
        for r in range(0, search_limit_t):
            if (dark_rows[r] > 0.22 and mean_rows[r] < 165.0) or (std_rows[r] > 35.0 and mean_rows[r] < 165.0):
                top_cut = max(0, r - 2)
                break

    # [3] 좌측 세로쓰기 본문 글자 침범 감지 (좌측 25% 탐색)
    search_limit_l = int(w * 0.25)
    dark_cols = np.array([(arr[:, c] < 135).mean() for c in range(w)])
    std_cols = np.array([arr[:, c].std() for c in range(w)])

    blank_run = 0
    blank_end = None
    for c in range(0, search_limit_l):
        if dark_cols[c] < 0.005 and std_cols[c] < 5.0:
            blank_run += 1
            if blank_run >= 10:
                blank_end = c
        else:
            if blank_end is not None:
                left_cut = c
                break
            blank_run = 0

    # [4] 우측 세로쓰기 본문 글자 침범 감지 (우측 25% 탐색)
    search_limit_r = int(w * 0.75)
    blank_r_run = 0
    blank_r_start = None
    for c in range(w - 1, search_limit_r, -1):
        if dark_cols[c] < 0.005 and std_cols[c] < 5.0:
            blank_r_run += 1
            if blank_r_run >= 10:
                blank_r_start = c
        else:
            if blank_r_start is not None:
                right_cut = c
                break
            blank_r_run = 0

    if (bottom_cut - top_cut) >= int(h * 0.40) and (right_cut - left_cut) >= int(w * 0.40):
        return img.crop((left_cut, top_cut, right_cut, bottom_cut))
    return img


def crop_rectangle(
    image: Image.Image,
    box: Box,
    padding_ratio: float = 0.0,
    auto_trim_text: bool = False,
) -> Image.Image:
    """직사각형 영역을 잘라내어 반환합니다. auto_trim_text=True 시 캡션/활자 침범을 자동 제거합니다."""
    w, h = image.size
    box_px = denormalize_box(box, w, h, padding_ratio=padding_ratio)
    cropped = image.crop(box_px)
    if auto_trim_text:
        return trim_visual_asset_borders(cropped)
    return cropped


def crop_polygon_rgba(
    image: Image.Image,
    polygon: List[Point],
    padding_ratio: float = 0.0,
) -> Image.Image:
    """
    비정형(누끼) 다각형 영역을 주변 텍스트 없이 투명 배경(RGBA PNG)으로 정밀 크롭합니다.
    """
    if not polygon or len(polygon) < 3:
        raise ValueError("다각형 크롭에는 최소 3개 이상의 좌표가 필요합니다.")

    w, h = image.size
    pts = denormalize_polygon(polygon, w, h)

    min_x = min(p[0] for p in pts)
    max_x = max(p[0] for p in pts)
    min_y = min(p[1] for p in pts)
    max_y = max(p[1] for p in pts)

    if padding_ratio > 0.0:
        box_w = max_x - min_x
        box_h = max_y - min_y
        pad_x = int(box_w * padding_ratio)
        pad_y = int(box_h * padding_ratio)
        min_x = max(0, min_x - pad_x)
        max_x = min(w, max_x + pad_x)
        min_y = max(0, min_y - pad_y)
        max_y = min(h, max_y + pad_y)

    crop_w = max(1, max_x - min_x)
    crop_h = max(1, max_y - min_y)

    src_rgba = image.convert("RGBA")
    cropped = src_rgba.crop((min_x, min_y, max_x, max_y))

    mask = Image.new("L", (crop_w, crop_h), 0)
    draw = ImageDraw.Draw(mask)

    relative_pts = [(p[0] - min_x, p[1] - min_y) for p in pts]
    draw.polygon(relative_pts, fill=255)

    cropped.putalpha(mask)
    return cropped


def render_layout_overlay(
    image: Image.Image,
    page_result: PageLayoutResult,
    font_size: int = 16,
) -> Image.Image:
    """
    원본 이미지 위에 파싱된 기사 세그먼트, 시각 자산, 독립 요소의 영역을 시각화합니다.
    """
    overlay_img = image.copy().convert("RGB")
    draw = ImageDraw.Draw(overlay_img)
    w, h = overlay_img.size

    # 1. 기사 레이아웃 세그먼트 렌더링 (파란색)
    for art in page_result.articles:
        for seg in art.layout_segments:
            l, t, r, b = denormalize_box(seg.box, w, h)
            draw.rectangle([l, t, r, b], outline=(33, 150, 243), width=3)
            label = f"[{art.id}] #{seg.seq}: {art.headline[:15]}"
            draw.text((l + 4, max(0, t - 20)), label, fill=(33, 150, 243))

    # 2. 독립 요소 (광고/공고 등) 렌더링 (주황색)
    for std in page_result.standalone_contents:
        if std.box:
            l, t, r, b = denormalize_box(std.box, w, h)
            draw.rectangle([l, t, r, b], outline=(255, 152, 0), width=3)
            label = f"[{std.content_type}] {std.id}"
            draw.text((l + 4, max(0, t - 20)), label, fill=(255, 152, 0))

    # 3. 시각 자산 (사진: 초록색, 비정형 누끼: 보라색) 렌더링
    for asset in page_result.visual_assets:
        if asset.shape_type == "irregular" and asset.polygon:
            pts = denormalize_polygon(asset.polygon, w, h)
            draw.polygon(pts, outline=(156, 39, 176), width=3)
            if pts:
                first_pt = pts[0]
                label = f"[{asset.asset_type}-누끼] {asset.id}"
                draw.text((first_pt[0] + 4, max(0, first_pt[1] - 20)), label, fill=(156, 39, 176))
        elif asset.box:
            l, t, r, b = denormalize_box(asset.box, w, h)
            draw.rectangle([l, t, r, b], outline=(76, 175, 80), width=3)
            label = f"[{asset.asset_type}] {asset.id}"
            draw.text((l + 4, max(0, t - 20)), label, fill=(76, 175, 80))

    return overlay_img


def calculate_box_iou(box1: Box, box2: Box) -> float:
    """두 정규화된 0~1000 Box [ymin, xmin, ymax, xmax] 간의 IoU (Intersection over Union)를 계산합니다."""
    inter_ymin = max(box1.ymin, box2.ymin)
    inter_xmin = max(box1.xmin, box2.xmin)
    inter_ymax = min(box1.ymax, box2.ymax)
    inter_xmax = min(box1.xmax, box2.xmax)

    inter_w = max(0.0, inter_xmax - inter_xmin)
    inter_h = max(0.0, inter_ymax - inter_ymin)
    inter_area = inter_w * inter_h

    area1 = max(0.0, box1.xmax - box1.xmin) * max(0.0, box1.ymax - box1.ymin)
    area2 = max(0.0, box2.xmax - box2.xmin) * max(0.0, box2.ymax - box2.ymin)
    union_area = area1 + area2 - inter_area

    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


def save_page_assets(
    image: Image.Image,
    page_result: PageLayoutResult,
    output_dir: Path,
    padding_ratio: float = 0.0,
    raw_page_result: Optional[PageLayoutResult] = None,
    verification_summary: Optional[Any] = None,
    embedded_images: Optional[List[Any]] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    신문 지면 분석 결과를 정밀한 하위 폴더 구조(articles, visual_assets, standalone)와
    표준화된 아카이브 텍스트 포맷으로 분리 저장합니다.
    PDF 내장 원본 이미지(embedded_images)가 전달된 경우 해당 영역과 지능형 IoU 매칭을 통해
    재래스터화/크롭 열화 없는 100% 원본 해상도 이미지를 직접 추출하여 저장합니다.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    articles_dir = output_dir / "articles"
    visual_dir = output_dir / "visual_assets"
    standalone_dir = output_dir / "standalone"

    articles_dir.mkdir(parents=True, exist_ok=True)
    visual_dir.mkdir(parents=True, exist_ok=True)
    standalone_dir.mkdir(parents=True, exist_ok=True)

    saved_files: List[str] = []

    # 1. page_meta.json 저장 (교정/검증 적용본)
    meta_path = output_dir / "page_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write(page_result.model_dump_json(indent=2))
    saved_files.append(meta_path.name)

    # 1-1. page_meta_raw.json 저장 (AI 교정 전 1차 OCR 원본 영구 보존)
    if raw_page_result is not None:
        raw_meta_path = output_dir / "page_meta_raw.json"
        with open(raw_meta_path, "w", encoding="utf-8") as f:
            f.write(raw_page_result.model_dump_json(indent=2))
        saved_files.append(raw_meta_path.name)

    # 1-2. verification_summary.json 저장 (교열 내역 및 변경 diff 보고서)
    if verification_summary is not None:
        verif_path = output_dir / "verification_summary.json"
        with open(verif_path, "w", encoding="utf-8") as f:
            if hasattr(verification_summary, "model_dump_json"):
                f.write(verification_summary.model_dump_json(indent=2))
            else:
                json.dump(verification_summary, f, ensure_ascii=False, indent=2)
        saved_files.append(verif_path.name)

    # 2. 통합 전사록 page_full_transcript.txt 저장
    full_transcript_path = output_dir / "page_full_transcript.txt"
    with open(full_transcript_path, "w", encoding="utf-8") as f:
        f.write(format_page_transcript(page_result))
    saved_files.append(full_transcript_path.name)

    # 3. 기사별 구조화 텍스트 (TXT 및 MD) 저장
    for idx, art in enumerate(page_result.articles, start=1):
        safe_hl = sanitize_filename(art.headline, max_len=30)
        formatted_txt = format_article_txt(art, page_result)
        formatted_md = format_article_md(art, page_result)

        # 3.1 하위 articles/ 폴더에 설명적인 파일명으로 저장
        article_txt_sub = articles_dir / f"{idx:02d}_{art.id}_{safe_hl}.txt"
        article_md_sub = articles_dir / f"{idx:02d}_{art.id}_{safe_hl}.md"

        with open(article_txt_sub, "w", encoding="utf-8") as f:
            f.write(formatted_txt)
        with open(article_md_sub, "w", encoding="utf-8") as f:
            f.write(formatted_md)

        # 3.2 상위 호환성을 위해 최상위 폴더에도 저장
        legacy_txt = output_dir / f"article_{art.id}.txt"
        with open(legacy_txt, "w", encoding="utf-8") as f:
            f.write(formatted_txt)

        saved_files.extend([article_txt_sub.name, legacy_txt.name])

    # 4. 시각 자산 크롭 저장 (CMS 미디어 충돌 방지용 전역 고유 파일명 포함)
    clean_date = (page_result.issue_date or "unknown_date").replace(".", "-").replace("/", "-")
    p_num = f"p{page_result.page_num:02d}" if page_result.page_num else "p01"
    global_prefix = f"{clean_date}_{p_num}"

    failed_assets: List[Dict[str, Any]] = []

    for idx, asset in enumerate(page_result.visual_assets, start=1):
        try:
            safe_type = sanitize_filename(asset.asset_type)
            unique_name = f"{global_prefix}_{asset.id}_{safe_type}"

            cropped = None
            is_native_extracted = False
            matched_emb = None

            # (1) PDF 내장 원본 이미지와의 지능형 매칭 (IoU >= 0.65)
            if embedded_images and asset.box:
                best_emb = None
                best_iou = 0.0
                for emb in embedded_images:
                    emb_box = getattr(emb, "box", None)
                    if emb_box:
                        iou = calculate_box_iou(asset.box, emb_box)
                        if iou > best_iou:
                            best_iou = iou
                            best_emb = emb

                if best_emb is not None and best_iou >= 0.65:
                    emb_img = getattr(best_emb, "image", None)
                    if emb_img is not None:
                        cropped = emb_img.copy()
                        is_native_extracted = True
                        matched_emb = best_emb
                        logger.info(
                            f"[ImageAsset] 자산 '{asset.id}'에 대해 PDF 원본 임베드 이미지(IoU={best_iou:.2f}, 해상도={cropped.size}) 직접 추출 적용"
                        )

            # (2) 비정형 누끼 다각형 크롭 (원본 매칭되지 않은 경우)
            if cropped is None and asset.shape_type == "irregular" and asset.polygon and len(asset.polygon) >= 3:
                try:
                    cropped = crop_polygon_rgba(image, asset.polygon, padding_ratio=padding_ratio)
                    global_img_path = visual_dir / f"{unique_name}.png"
                    sub_img_path = visual_dir / f"{asset.id}_{safe_type}.png"
                    root_img_path = output_dir / f"{asset.id}.png"

                    cropped.save(sub_img_path, format="PNG")
                    _link_or_copy(sub_img_path, global_img_path)
                    _link_or_copy(sub_img_path, root_img_path)
                    saved_files.extend([global_img_path.name, sub_img_path.name, root_img_path.name])
                except Exception as p_err:
                    logger.warning(f"[ImageAsset] 다각형 누끼 크롭 실패 (자산 '{asset.id}'): {p_err}")
                    failed_assets.append({"asset_id": asset.id, "reason": f"Polygon crop failed: {p_err}"})
                    cropped = None

            # (3) 직사각형 바운딩 박스 크롭 또는 원본 이미지 저장
            if cropped is not None:
                ext = "png" if (cropped.mode == "RGBA" or (is_native_extracted and getattr(matched_emb, "raw_format", None) == "PNG")) else "jpg"
                fmt = "PNG" if ext == "png" else "JPEG"

                global_img_path = visual_dir / f"{unique_name}.{ext}"
                sub_img_path = visual_dir / f"{asset.id}_{safe_type}.{ext}"
                root_img_path = output_dir / f"{asset.id}.{ext}"

                # 원본 스트림 바이트가 있으면 무손실 직접 저장
                if is_native_extracted and matched_emb and getattr(matched_emb, "raw_bytes", None) and fmt == "JPEG":
                    sub_img_path.write_bytes(matched_emb.raw_bytes)
                else:
                    save_img = cropped if fmt == "PNG" else cropped.convert("RGB")
                    save_kwargs = {"quality": 95} if fmt == "JPEG" else {}
                    save_img.save(sub_img_path, format=fmt, **save_kwargs)

                _link_or_copy(sub_img_path, global_img_path)
                _link_or_copy(sub_img_path, root_img_path)
                saved_files.extend([global_img_path.name, sub_img_path.name, root_img_path.name])

            elif asset.box:
                cropped = crop_rectangle(image, asset.box, padding_ratio=padding_ratio, auto_trim_text=True)

                global_img_path = visual_dir / f"{unique_name}.jpg"
                sub_img_path = visual_dir / f"{asset.id}_{safe_type}.jpg"
                root_img_path = output_dir / f"{asset.id}.jpg"

                cropped.convert("RGB").save(sub_img_path, format="JPEG", quality=95)
                _link_or_copy(sub_img_path, global_img_path)
                _link_or_copy(sub_img_path, root_img_path)
                saved_files.extend([global_img_path.name, sub_img_path.name, root_img_path.name])
            else:
                logger.warning(f"[ImageAsset] 자산 '{asset.id}'의 좌표(box/polygon)가 없어 저장을 건너뜁니다.")
                failed_assets.append({"asset_id": asset.id, "reason": "No coordinates (box or polygon)"})
        except Exception as a_err:
            logger.warning(f"[ImageAsset] 시각 자산 '{asset.id}' 저장 중 예외 발생: {a_err}", exc_info=True)
            failed_assets.append({"asset_id": asset.id, "reason": str(a_err)})

    # 4-1. [누락 방지 안전망] PDF 내장 이미지 중 VLM이 박스를 놓친 독립 사진(크기 60px 이상, 비전면) 자동 구조화 보존
    if embedded_images:
        used_indices = {getattr(best_emb, "index", -1) for best_emb in [getattr(a, "_matched_emb", None) for a in page_result.visual_assets] if best_emb is not None}
        for emb in embedded_images:
            if getattr(emb, "is_full_page", False):
                continue
            emb_idx = getattr(emb, "index", -1)
            # 이미 매칭된 임베드 이미지는 건너뜀
            if emb_idx in used_indices:
                continue
            emb_box = getattr(emb, "box", None)
            if not emb_box:
                continue

            # 이미 매칭된 VLM visual_asset과의 IoU가 0.4 이상인 경우 중복 추출 방지
            is_already_covered = False
            for v in page_result.visual_assets:
                if v.box and calculate_box_iou(v.box, emb_box) >= 0.40:
                    is_already_covered = True
                    break
            if is_already_covered:
                continue

            # 독립된 미추출 유효 사진(가로/세로 60px 이상)인 경우 자동 복원
            emb_img = getattr(emb, "image", None)
            if emb_img and emb_img.width >= 60 and emb_img.height >= 60:
                recovered_id = f"img_auto_emb_{emb_idx}"
                unique_name = f"{global_prefix}_{recovered_id}_photo"
                logger.info(
                    f"[ImageAsset] VLM이 놓친 PDF 내장 고유 사진 자동 복원: {recovered_id} (크기={emb_img.size})"
                )

                sub_img_path = visual_dir / f"{recovered_id}_photo.jpg"
                global_img_path = visual_dir / f"{unique_name}.jpg"
                root_img_path = output_dir / f"{recovered_id}.jpg"

                emb_raw = getattr(emb, "raw_bytes", None)
                if emb_raw and getattr(emb, "raw_format", None) == "JPEG":
                    sub_img_path.write_bytes(emb_raw)
                else:
                    emb_img.convert("RGB").save(sub_img_path, format="JPEG", quality=95)

                _link_or_copy(sub_img_path, global_img_path)
                _link_or_copy(sub_img_path, root_img_path)
                saved_files.extend([global_img_path.name, sub_img_path.name, root_img_path.name])

    # 5. 독립 요소(광고/공고 등) 크롭 저장
    for idx, std in enumerate(page_result.standalone_contents, start=1):
        if std.box:
            try:
                safe_type = sanitize_filename(std.content_type)
                cropped = crop_rectangle(image, std.box, padding_ratio=padding_ratio)

                sub_ad_path = standalone_dir / f"{std.id}_{safe_type}.jpg"
                root_ad_path = output_dir / f"{std.id}.jpg"

                cropped.convert("RGB").save(sub_ad_path, format="JPEG", quality=90)
                _link_or_copy(sub_ad_path, root_ad_path)
                saved_files.extend([sub_ad_path.name, root_ad_path.name])
            except Exception as std_err:
                logger.warning(f"[Standalone] 독립 요소 '{std.id}' 저장 실패: {std_err}")

    # 6. CMS 웹 뉴스 업로드용 JSON 페이로드 자동 생성 (기사-사진 기하학적 매칭 포함)
    try:
        from gp_newspaper_ocr.exporter.cms_exporter import export_page_cms_articles
        cms_payloads = export_page_cms_articles(page_result, output_dir)
        for cp in cms_payloads:
            saved_files.append(f"{cp.newspaper_meta.get('original_article_id')}_cms.json")
    except Exception as cms_err:
        logger.warning(f"[CMS Export] CMS 페이로드 생성 실패: {cms_err}")

    # 7. 디버그 오버레이 시각화 이미지 생성
    try:
        overlay = render_layout_overlay(image, page_result)
        overlay_path = output_dir / "debug_overlay.jpg"
        overlay.save(overlay_path, format="JPEG", quality=90)
        saved_files.append(overlay_path.name)
    except Exception as ov_err:
        logger.warning(f"[Overlay] 디버그 오버레이 생성 실패: {ov_err}")

    return {
        "output_dir": str(output_dir),
        "articles_dir": str(articles_dir),
        "visual_dir": str(visual_dir),
        "standalone_dir": str(standalone_dir),
        "saved_files": saved_files,
        "failed_assets": failed_assets,
        "article_count": len(page_result.articles),
        "visual_asset_count": len(page_result.visual_assets),
        "standalone_count": len(page_result.standalone_contents),
    }
