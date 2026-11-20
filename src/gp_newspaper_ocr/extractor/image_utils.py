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


def _link_or_copy(src: Path, dst: Path, overwrite: bool = False) -> None:
    """
    하드링크(os.link)를 우선 생성하여 디스크 중복 점유(3배 낭비)를 방지하고
    하드링크가 불가한 파일시스템 환경에서는 파일 복사로 안전하게 폴백합니다.
    """
    if dst.exists():
        if not overwrite:
            return
        try:
            if src.exists() and dst.samefile(src):
                return
        except Exception:
            pass
        try:
            dst.unlink()
        except Exception:
            return
    try:
        os.link(src, dst)
    except Exception:
        try:
            shutil.copyfile(src, dst)
        except Exception as e:
            logger.debug(f"Failed to link or copy {src} to {dst}: {e}")


from gp_newspaper_ocr.config import settings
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

    if article.attached_image_ids:
        cap_lines: List[str] = []
        for idx, img_id in enumerate(article.attached_image_ids, start=1):
            va = next((a for a in page_result.visual_assets if a.id == img_id), None)
            if va is not None:
                cap_txt = (va.caption or "").strip() or (va.context_text or "").strip() or "(캡션 없음)"
                cap_lines.append(f"  {idx}. [{va.id} / {va.asset_type}] {cap_txt}")
            else:
                cap_lines.append(f"  {idx}. [{img_id}] (캡션 없음)")
        if cap_lines:
            lines.append("[첨부 사진 및 캡션]")
            lines.extend(cap_lines)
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

    if article.attached_image_ids:
        lines.extend(["", "### 📷 첨부 사진 및 캡션", ""])
        for idx, img_id in enumerate(article.attached_image_ids, start=1):
            va = next((a for a in page_result.visual_assets if a.id == img_id), None)
            if va is not None:
                cap_txt = (va.caption or "").strip() or (va.context_text or "").strip() or "(캡션 없음)"
                lines.append(f"{idx}. **`{va.id}` ({va.asset_type})**: {cap_txt}")
            else:
                lines.append(f"{idx}. **`{img_id}`**: (캡션 없음)")
        lines.append("")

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
    크롭된 시각 자산(사진) 외곽의 캡션 텍스트(▲ ▷ 등), 인접 세로쓰기 본문 활자,
    및 여백을 2-Pass 적응형 여백 점프(96th-percentile Gutter-Jump) 알고리즘으로 정밀 제거합니다.
    """
    arr = np.asarray(img.convert("L"), dtype=np.float32)
    h, w = arr.shape
    if h < 50 or w < 50:
        return img

    # 사진이 크롭 면적의 85% 이상을 채워도 96백분위수로 실제 신문지 바탕 휘도(bg) 안정 추정
    bg = float(np.clip(np.percentile(arr, 96), 175.0, 248.0))
    ink_thresh = max(32.0, bg * 0.20)
    ink_mask = (bg - arr) > ink_thresh

    def _trim_axis(
        mask_2d: np.ndarray,
        axis: int,
        max_head_frac: float,
        max_tail_frac: float,
    ) -> Tuple[int, int]:
        frac = mask_2d.mean(axis=1 if axis == 0 else 0)
        n = len(frac)
        blank_edge = frac < 0.06
        blank_gutter = frac < 0.12

        start = 0
        head_lim = int(n * max_head_frac)
        while start < head_lim and blank_edge[start]:
            start += 1

        end = n
        tail_lim = n - int(n * max_tail_frac)
        while end > tail_lim and blank_edge[end - 1]:
            end -= 1

        # 외곽 틈(>=3px 저밀도 여백 밴드) 너머 안쪽에 조밀한 사진 망점(>=0.32)이 시작되면 외곽 활자/캡션/괘선을 점프 제거
        run = 0
        gutter_end: Optional[int] = None
        for i in range(start, head_lim):
            if blank_gutter[i]:
                run += 1
                if run >= 3:
                    gutter_end = i + 1
            else:
                run = 0
        if gutter_end is not None:
            after_slice = frac[gutter_end : min(n, gutter_end + max(15, int(n * 0.18)))]
            if len(after_slice) > 0 and float(after_slice.mean()) >= 0.32:
                g = gutter_end
                while g < head_lim and blank_gutter[g]:
                    g += 1
                start = g

        run = 0
        gutter_start: Optional[int] = None
        for i in range(end - 1, tail_lim - 1, -1):
            if blank_gutter[i]:
                run += 1
                if run >= 3:
                    gutter_start = i
            else:
                run = 0
        if gutter_start is not None:
            before_slice = frac[max(0, gutter_start - max(15, int(n * 0.18))) : gutter_start]
            if len(before_slice) > 0 and float(before_slice.mean()) >= 0.32:
                g = gutter_start
                while g > tail_lim and blank_gutter[g - 1]:
                    g -= 1
                end = g

        return start, end

    # 2-Pass 교대 트리밍: 1) 좌우 넓은 인접 본문 칼럼 제거 -> 2) 상하 캡션·본문 행 제거 -> 3) 좌우 정밀 보정
    l1, r1 = _trim_axis(ink_mask, axis=1, max_head_frac=0.42, max_tail_frac=0.42)
    t1, b1 = _trim_axis(ink_mask[:, l1:r1], axis=0, max_head_frac=0.35, max_tail_frac=0.40)
    l2, r2 = _trim_axis(ink_mask[t1:b1, l1:r1], axis=1, max_head_frac=0.22, max_tail_frac=0.22)
    left_cut, right_cut = l1 + l2, l1 + r2
    top_cut, bottom_cut = t1, b1

    if (bottom_cut - top_cut) >= int(h * 0.45) and (right_cut - left_cut) >= int(w * 0.45):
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

    # 2x 슈퍼샘플링 알파 마스크로 비정형 누끼 경계 계단 현상(Aliasing) 완화
    ss = 2
    hi_mask = Image.new("L", (crop_w * ss, crop_h * ss), 0)
    hi_draw = ImageDraw.Draw(hi_mask)
    relative_pts = [((p[0] - min_x) * ss, (p[1] - min_y) * ss) for p in pts]
    hi_draw.polygon(relative_pts, fill=255)
    mask = hi_mask.resize((crop_w, crop_h), Image.Resampling.LANCZOS)

    cropped.putalpha(mask)
    return cropped


def _load_overlay_font(font_size: int = 16) -> Any:
    """오버레이 한글 라벨이 깨지지 않도록 시스템 한글 폰트를 로드합니다."""
    size = max(10, int(font_size))
    candidates = [
        Path("C:/Windows/Fonts/malgunbd.ttf"),
        Path("C:/Windows/Fonts/malgun.ttf"),
        Path("C:/Windows/Fonts/NanumGothicBold.ttf"),
        Path("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"),
        Path("/System/Library/Fonts/AppleSDGothicNeo.ttc"),
    ]
    for cand in candidates:
        if cand.is_file():
            try:
                return ImageFont.truetype(str(cand), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_layout_overlay(
    image: Image.Image,
    page_result: PageLayoutResult,
    font_size: int = 16,
) -> Image.Image:
    """
    원본 이미지 위에 파싱된 기사 세그먼트, 시각 자산, 독립 요소의 영역을 시각화합니다.
    라벨 태그는 각 박스 내부 좌상단에 배치하며, 인접 태그와 겹칠 경우 수직 오프셋으로 자동 회피합니다.
    """
    overlay_img = image.copy().convert("RGB")
    draw = ImageDraw.Draw(overlay_img)
    w, h = overlay_img.size
    eff_font_size = max(12, int(round(font_size * max(1.0, w / 1600.0))))
    font = _load_overlay_font(eff_font_size)
    placed_tags: List[Tuple[int, int, int, int]] = []

    def _compact_headline(hl: str) -> str:
        s = re.sub(r"\([가-힣\s]+\)", "", hl or "").strip()
        return (s or (hl or ""))[:14]

    def _draw_tag(x: int, y: int, text: str, bg_color: Tuple[int, int, int], box_bottom: Optional[int] = None) -> None:
        tx = max(3, min(x, max(3, w - 60)))
        ty = max(3, y + 3)
        try:
            tb = draw.textbbox((tx, ty), text, font=font)
            tw = max(10, tb[2] - tb[0])
            th = max(10, tb[3] - tb[1])
            if tx + tw + 6 > w:
                tx = max(3, w - tw - 6)
            for _ in range(5):
                cand = (tx - 3, ty - 2, tx + tw + 3, ty + th + 2)
                conflict = any(
                    not (cand[2] < ex[0] or cand[0] > ex[2] or cand[3] < ex[1] or cand[1] > ex[3])
                    for ex in placed_tags
                )
                if not conflict:
                    break
                next_ty = ty + th + 5
                if box_bottom is not None and next_ty + th > box_bottom and box_bottom - y > th + 6:
                    break
                ty = min(h - th - 4, next_ty)
            tb = draw.textbbox((tx, ty), text, font=font)
            rect = (tb[0] - 3, tb[1] - 2, tb[2] + 3, tb[3] + 2)
            placed_tags.append(rect)
            draw.rectangle(list(rect), fill=bg_color)
            draw.text((tx, ty), text, fill=(255, 255, 255), font=font)
        except Exception:
            draw.text((tx, ty), text, fill=bg_color, font=font)

    # 1. 기사 레이아웃 세그먼트 렌더링 (파란색)
    for art in page_result.articles:
        short_hl = _compact_headline(art.headline)
        for seg in art.layout_segments:
            l, t, r, b = denormalize_box(seg.box, w, h)
            draw.rectangle([l, t, r, b], outline=(33, 150, 243), width=3)
            label = f"[{art.id}] #{seg.seq}: {short_hl}"
            _draw_tag(l + 4, t, label, (33, 150, 243), box_bottom=b)

    # 2. 독립 요소 (광고/공고 등) 렌더링 (주황색)
    for std in page_result.standalone_contents:
        if std.box:
            l, t, r, b = denormalize_box(std.box, w, h)
            draw.rectangle([l, t, r, b], outline=(255, 152, 0), width=3)
            label = f"[{std.content_type}] {std.id}"
            _draw_tag(l + 4, t, label, (230, 126, 34), box_bottom=b)

    # 3. 시각 자산 (사진: 초록색, 비정형 누끼: 보라색) 렌더링
    for asset in page_result.visual_assets:
        if asset.shape_type == "irregular" and asset.polygon:
            pts = denormalize_polygon(asset.polygon, w, h)
            draw.polygon(pts, outline=(156, 39, 176), width=3)
            if pts:
                first_pt = pts[0]
                label = f"[{asset.asset_type}-누끼] {asset.id}"
                _draw_tag(first_pt[0] + 4, first_pt[1], label, (156, 39, 176))
        elif asset.box:
            l, t, r, b = denormalize_box(asset.box, w, h)
            draw.rectangle([l, t, r, b], outline=(76, 175, 80), width=3)
            label = f"[{asset.asset_type}] {asset.id}"
            _draw_tag(l + 4, t, label, (56, 142, 60), box_bottom=b)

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


def _clean_stale_article_files(output_dir: Path, articles_dir: Path) -> None:
    """표제/ID 변경 후 재저장 시 이전 기사 TXT/MD/CMS JSON 유령 파일을 정리합니다."""
    if articles_dir.is_dir():
        for pattern in ("*.txt", "*.md", "*_cms.json"):
            for old_f in articles_dir.glob(pattern):
                old_f.unlink(missing_ok=True)
    for old_legacy in output_dir.glob("article_*.txt"):
        old_legacy.unlink(missing_ok=True)


def _match_asset_stem(stem: str, asset_id: str) -> bool:
    """`img_1`이 `img_10`에 부분 오매칭되지 않도록 정확한 식별자 경계로 파일 스템을 판별합니다."""
    if not stem or not asset_id:
        return False
    return (
        stem == asset_id
        or stem.startswith(f"{asset_id}_")
        or f"_{asset_id}_" in stem
        or stem.endswith(f"_{asset_id}")
    )


def _find_visual_asset_image_relpath(output_dir: Path, asset_id: str) -> Optional[str]:
    """visual_assets/ 또는 루트에서 특정 asset_id의 대표 이미지 상대경로를 찾습니다."""
    visual_dir = output_dir / "visual_assets"
    if visual_dir.is_dir():
        matches = sorted(
            p
            for p in visual_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            and _match_asset_stem(p.stem, asset_id)
        )
        if matches:
            # 짧은/표준 파일명({id}_{type}.ext) 우선
            matches.sort(key=lambda p: (len(p.name), p.name))
            return f"visual_assets/{matches[0].name}"
    if output_dir.is_dir():
        root_matches = sorted(
            p
            for p in output_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            and _match_asset_stem(p.stem, asset_id)
        )
        if root_matches:
            return root_matches[0].name
    return None


def _write_visual_captions_manifest(page_result: PageLayoutResult, output_dir: Path) -> List[str]:
    """visual_assets/captions_manifest.json 및 visual_assets/captions.txt를 생성·갱신합니다."""
    output_dir = Path(output_dir)
    visual_dir = output_dir / "visual_assets"
    visual_dir.mkdir(parents=True, exist_ok=True)

    items: List[Dict[str, Any]] = []
    txt_lines = [
        "=" * 72,
        f" [사진·도표 캡션 목록] {page_result.masthead or '신문'} | {page_result.issue_date or '미상'} {page_result.page_num or ''}면",
        "=" * 72,
        "",
    ]

    for idx, va in enumerate(page_result.visual_assets, start=1):
        attached_arts = [art for art in page_result.articles if va.id in (art.attached_image_ids or [])]
        rel_img = _find_visual_asset_image_relpath(output_dir, va.id)
        cap = (va.caption or "").strip()
        ctx = (va.context_text or "").strip()
        items.append(
            {
                "asset_id": va.id,
                "asset_type": va.asset_type,
                "caption": cap,
                "context_text": ctx,
                "attached_article_ids": [a.id for a in attached_arts],
                "attached_headlines": [a.headline for a in attached_arts],
                "image_file": rel_img,
            }
        )
        art_label = ", ".join(f"{a.id}({a.headline[:24]})" for a in attached_arts) or "연계 기사 미지정"
        txt_lines.extend([
            f"[{idx}] {va.id} ({va.asset_type})",
            f"  - 연계 기사 : {art_label}",
            f"  - 사진 파일 : {rel_img or '없음'}",
            f"  - 캡션      : {cap or '(없음)'}",
            f"  - 내재/문맥 : {ctx or '(없음)'}",
            "",
        ])

    if not page_result.visual_assets:
        txt_lines.append("(추출된 시각 자산 없음)")

    manifest_path = visual_dir / "captions_manifest.json"
    manifest_payload = {
        "issue_date": page_result.issue_date,
        "issue_number": page_result.issue_number,
        "page_num": page_result.page_num,
        "masthead": page_result.masthead,
        "asset_count": len(items),
        "assets": items,
    }
    manifest_path.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    captions_txt_path = visual_dir / "captions.txt"
    captions_txt_path.write_text("\n".join(txt_lines), encoding="utf-8")

    return ["visual_assets/captions_manifest.json", "visual_assets/captions.txt"]


def _remove_visual_asset_files(output_dir: Path, asset_id: str) -> List[str]:
    """특정 asset_id에 해당하는 크롭 이미지 파일만 visual_assets/ 및 루트에서 제거합니다."""
    removed: List[str] = []
    for search_dir in (output_dir / "visual_assets", output_dir):
        if not search_dir.is_dir():
            continue
        for f in search_dir.iterdir():
            if not f.is_file() or f.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            if _match_asset_stem(f.stem, asset_id):
                try:
                    f.unlink(missing_ok=True)
                    removed.append(f.name)
                except OSError as e:
                    logger.warning(f"[ImageAsset] 파일 삭제 실패 ({f}): {e}")
    return removed


def _save_debug_overlay(
    image: Image.Image,
    page_result: PageLayoutResult,
    output_dir: Path,
) -> Optional[str]:
    """debug_overlay.jpg를 현재 레이아웃 메타데이터 기준으로 생성/갱신합니다."""
    try:
        max_ov_dim = max(400, int(getattr(settings, "overlay_max_dimension", 2200)))
        ov_qual = max(40, min(95, int(getattr(settings, "overlay_jpeg_quality", 82))))
        ov_src = image
        if max(image.width, image.height) > max_ov_dim:
            ov_scale = max_ov_dim / max(image.width, image.height)
            ov_src = image.resize(
                (max(1, int(round(image.width * ov_scale))), max(1, int(round(image.height * ov_scale)))),
                Image.Resampling.LANCZOS,
            )
        overlay = render_layout_overlay(ov_src, page_result)
        overlay_path = output_dir / "debug_overlay.jpg"
        overlay.save(overlay_path, format="JPEG", quality=ov_qual, optimize=True)
        return overlay_path.name
    except Exception as ov_err:
        logger.warning(f"[Overlay] 디버그 오버레이 생성 실패: {ov_err}")
        return None


def save_page_text_assets(
    page_result: PageLayoutResult,
    output_dir: Path,
) -> Dict[str, Any]:
    """
    시각 자산 크롭/디버그 오버레이를 건드리지 않고 텍스트·메타·CMS 산출물만 고속 갱신합니다.
    (QA 텍스트 편집 시 PDF 원본 임베드 이미지 유실 및 불필요한 재크롭 방지)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    articles_dir = output_dir / "articles"
    articles_dir.mkdir(parents=True, exist_ok=True)

    saved_files: List[str] = []

    meta_path = output_dir / "page_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write(page_result.model_dump_json(indent=2))
    saved_files.append(meta_path.name)

    full_transcript_path = output_dir / "page_full_transcript.txt"
    with open(full_transcript_path, "w", encoding="utf-8") as f:
        f.write(format_page_transcript(page_result))
    saved_files.append(full_transcript_path.name)

    # 표제/ID 변경 시 이전 파일명 및 구 CMS JSON 잔존 방지를 위해 정리 후 재생성
    _clean_stale_article_files(output_dir, articles_dir)

    for idx, art in enumerate(page_result.articles, start=1):
        safe_hl = sanitize_filename(art.headline, max_len=30)
        formatted_txt = format_article_txt(art, page_result)
        formatted_md = format_article_md(art, page_result)

        article_txt_sub = articles_dir / f"{idx:02d}_{art.id}_{safe_hl}.txt"
        article_md_sub = articles_dir / f"{idx:02d}_{art.id}_{safe_hl}.md"
        article_txt_sub.write_text(formatted_txt, encoding="utf-8")
        article_md_sub.write_text(formatted_md, encoding="utf-8")

        legacy_txt = output_dir / f"article_{art.id}.txt"
        legacy_txt.write_text(formatted_txt, encoding="utf-8")
        saved_files.extend([article_txt_sub.name, legacy_txt.name])

    saved_files.extend(_write_visual_captions_manifest(page_result, output_dir))

    try:
        from gp_newspaper_ocr.exporter.cms_exporter import export_page_cms_articles
        cms_payloads = export_page_cms_articles(page_result, output_dir)
        for cp in cms_payloads:
            saved_files.append(f"{cp.newspaper_meta.get('original_article_id')}_cms.json")
    except Exception as cms_err:
        logger.warning(f"[CMS Export] CMS 페이로드 갱신 실패: {cms_err}")

    return {
        "output_dir": str(output_dir),
        "saved_files": saved_files,
        "article_count": len(page_result.articles),
    }


def save_page_assets(
    image: Image.Image,
    page_result: PageLayoutResult,
    output_dir: Path,
    padding_ratio: float = 0.0,
    raw_page_result: Optional[PageLayoutResult] = None,
    verification_summary: Optional[Any] = None,
    embedded_images: Optional[List[Any]] = None,
    auto_trim_text: bool = True,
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
    verif_path = output_dir / "verification_summary.json"
    if verification_summary is not None:
        with open(verif_path, "w", encoding="utf-8") as f:
            if hasattr(verification_summary, "model_dump_json"):
                f.write(verification_summary.model_dump_json(indent=2))
            else:
                json.dump(verification_summary, f, ensure_ascii=False, indent=2)
        saved_files.append(verif_path.name)
    elif raw_page_result is not None and verif_path.exists():
        verif_path.unlink(missing_ok=True)

    # 2. 통합 전사록 page_full_transcript.txt 저장
    full_transcript_path = output_dir / "page_full_transcript.txt"
    with open(full_transcript_path, "w", encoding="utf-8") as f:
        f.write(format_page_transcript(page_result))
    saved_files.append(full_transcript_path.name)

    # 3. 기사별 구조화 텍스트 (TXT 및 MD) 저장 (표제/ID 변경 시 이전 파일 및 구 CMS JSON 정리)
    _clean_stale_article_files(output_dir, articles_dir)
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

    # 4. 시각 자산 크롭 저장 (재실행/재크롭 시 구버전 잔존 파일 사전 정리)
    for stale_dir in (visual_dir, standalone_dir):
        if stale_dir.is_dir():
            for old_img in stale_dir.iterdir():
                if old_img.is_file() and old_img.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    try:
                        old_img.unlink(missing_ok=True)
                    except OSError:
                        pass
    for old_root_pat in (
        "img_*.*",
        "ad_*.*",
        "masthead*.*",
        "ann_*.*",
        "announcement*.*",
        "editorial_note*.*",
        "other_*.*",
    ):
        for old_root_img in output_dir.glob(old_root_pat):
            if old_root_img.is_file() and old_root_img.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                try:
                    old_root_img.unlink(missing_ok=True)
                except OSError:
                    pass

    clean_date = (page_result.issue_date or "unknown_date").replace(".", "-").replace("/", "-")
    p_num = f"p{page_result.page_num:02d}" if page_result.page_num else "p01"
    global_prefix = f"{clean_date}_{p_num}"

    failed_assets: List[Dict[str, Any]] = []
    matched_emb_indices: set[int] = set()
    recovered_assets: List[ImageAsset] = []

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
                        matched_emb_indices.add(getattr(best_emb, "index", -1))
                        logger.info(
                            f"[ImageAsset] 자산 '{asset.id}'에 대해 PDF 원본 임베드 이미지(IoU={best_iou:.2f}, 해상도={cropped.size}) 직접 추출 적용"
                        )

            # (2) 비정형 누끼 다각형 크롭 (원본 매칭되지 않은 경우)
            saved_irregular = False
            if cropped is None and asset.shape_type == "irregular" and asset.polygon and len(asset.polygon) >= 3:
                try:
                    cropped = crop_polygon_rgba(image, asset.polygon, padding_ratio=padding_ratio)
                    global_img_path = visual_dir / f"{unique_name}.png"
                    sub_img_path = visual_dir / f"{asset.id}_{safe_type}.png"
                    root_img_path = output_dir / f"{asset.id}.png"

                    cropped.save(sub_img_path, format="PNG")
                    _link_or_copy(sub_img_path, global_img_path, overwrite=True)
                    _link_or_copy(sub_img_path, root_img_path, overwrite=True)
                    saved_files.extend([global_img_path.name, sub_img_path.name, root_img_path.name])
                    saved_irregular = True
                except Exception as p_err:
                    logger.warning(f"[ImageAsset] 다각형 누끼 크롭 실패 (자산 '{asset.id}'): {p_err}")
                    failed_assets.append({"asset_id": asset.id, "reason": f"Polygon crop failed: {p_err}"})
                    cropped = None

            # (3) 직사각형 바운딩 박스 크롭 또는 원본 이미지 저장 (누끼 중복 저장 방지)
            if saved_irregular:
                pass
            elif cropped is not None:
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

                _link_or_copy(sub_img_path, global_img_path, overwrite=True)
                _link_or_copy(sub_img_path, root_img_path, overwrite=True)
                saved_files.extend([global_img_path.name, sub_img_path.name, root_img_path.name])

            elif asset.box:
                # 시각 자산 직사각형 크롭은 주변 본문 활자·캡션 침범을 막기 위해 padding_ratio=0.0 고정
                cropped = crop_rectangle(
                    image,
                    asset.box,
                    padding_ratio=0.0,
                    auto_trim_text=(auto_trim_text and asset.asset_type == "photo"),
                )

                global_img_path = visual_dir / f"{unique_name}.jpg"
                sub_img_path = visual_dir / f"{asset.id}_{safe_type}.jpg"
                root_img_path = output_dir / f"{asset.id}.jpg"

                cropped.convert("RGB").save(sub_img_path, format="JPEG", quality=95)
                _link_or_copy(sub_img_path, global_img_path, overwrite=True)
                _link_or_copy(sub_img_path, root_img_path, overwrite=True)
                saved_files.extend([global_img_path.name, sub_img_path.name, root_img_path.name])
            else:
                logger.warning(f"[ImageAsset] 자산 '{asset.id}'의 좌표(box/polygon)가 없어 저장을 건너뜁니다.")
                failed_assets.append({"asset_id": asset.id, "reason": "No coordinates (box or polygon)"})
        except Exception as a_err:
            logger.warning(f"[ImageAsset] 시각 자산 '{asset.id}' 저장 중 예외 발생: {a_err}", exc_info=True)
            failed_assets.append({"asset_id": asset.id, "reason": str(a_err)})

    # 4-1. [누락 방지 안전망] PDF 내장 이미지 중 VLM이 박스를 놓친 독립 사진(크기 60px 이상, 비전면) 자동 구조화 보존
    if embedded_images:
        used_indices = matched_emb_indices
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

                _link_or_copy(sub_img_path, global_img_path, overwrite=True)
                _link_or_copy(sub_img_path, root_img_path, overwrite=True)
                saved_files.extend([global_img_path.name, sub_img_path.name, root_img_path.name])
                if not any(v.id == recovered_id for v in page_result.visual_assets):
                    recovered_assets.append(
                        ImageAsset(
                            id=recovered_id,
                            asset_type="photo",
                            shape_type="rectangle",
                            box=emb_box,
                            context_text="PDF 내장 원본 이미지 자동 복원",
                        )
                    )

    page_result_for_save = (
        page_result.model_copy(update={"visual_assets": [*page_result.visual_assets, *recovered_assets]})
        if recovered_assets
        else page_result
    )
    if recovered_assets:
        with open(meta_path, "w", encoding="utf-8") as f:
            f.write(page_result_for_save.model_dump_json(indent=2))

    # 5. 독립 요소(광고/공고 등) 크롭 저장
    for idx, std in enumerate(page_result_for_save.standalone_contents, start=1):
        if std.box:
            try:
                safe_type = sanitize_filename(std.content_type)
                cropped = crop_rectangle(image, std.box, padding_ratio=padding_ratio)

                sub_ad_path = standalone_dir / f"{std.id}_{safe_type}.jpg"
                root_ad_path = output_dir / f"{std.id}.jpg"

                cropped.convert("RGB").save(sub_ad_path, format="JPEG", quality=90)
                _link_or_copy(sub_ad_path, root_ad_path, overwrite=True)
                saved_files.extend([sub_ad_path.name, root_ad_path.name])
            except Exception as std_err:
                logger.warning(f"[Standalone] 독립 요소 '{std.id}' 저장 실패: {std_err}")

    # 6. 사진·도표 캡션 매니페스트 및 CMS 웹 뉴스 업로드용 JSON 페이로드 생성
    saved_files.extend(_write_visual_captions_manifest(page_result_for_save, output_dir))

    try:
        from gp_newspaper_ocr.exporter.cms_exporter import export_page_cms_articles
        cms_payloads = export_page_cms_articles(page_result_for_save, output_dir)
        for cp in cms_payloads:
            saved_files.append(f"{cp.newspaper_meta.get('original_article_id')}_cms.json")
    except Exception as cms_err:
        logger.warning(f"[CMS Export] CMS 페이로드 생성 실패: {cms_err}")

    # 7. 디버그 오버레이 시각화 이미지 생성 (해상도 상한 및 JPEG 압축으로 디스크 용량 절감)
    ov_name = _save_debug_overlay(image, page_result_for_save, output_dir)
    if ov_name:
        saved_files.append(ov_name)

    return {
        "output_dir": str(output_dir),
        "articles_dir": str(articles_dir),
        "visual_dir": str(visual_dir),
        "standalone_dir": str(standalone_dir),
        "saved_files": saved_files,
        "failed_assets": failed_assets,
        "article_count": len(page_result_for_save.articles),
        "visual_asset_count": len(page_result_for_save.visual_assets),
        "standalone_count": len(page_result_for_save.standalone_contents),
    }


def recrop_single_visual_asset(
    image: Image.Image,
    page_result: PageLayoutResult,
    asset_id: str,
    output_dir: Path,
    *,
    padding_ratio: float = 0.0,
    auto_trim_text: bool = False,
) -> Dict[str, Any]:
    """
    다른 시각 자산·PDF 내장 원본·독립 광고 크롭을 건드리지 않고,
    지정한 `asset_id` 1건의 크롭 이미지와 메타데이터·텍스트·캡션 매니페스트·CMS·오버레이만 부분 갱신합니다.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    visual_dir = output_dir / "visual_assets"
    visual_dir.mkdir(parents=True, exist_ok=True)

    target_asset = next((a for a in page_result.visual_assets if a.id == asset_id), None)
    if target_asset is None:
        raise ValueError(f"시각 자산 '{asset_id}'을(를) page_result에서 찾을 수 없습니다.")

    removed_files = _remove_visual_asset_files(output_dir, asset_id)

    clean_date = (page_result.issue_date or "unknown_date").replace(".", "-").replace("/", "-")
    p_num = f"p{page_result.page_num:02d}" if page_result.page_num else "p01"
    global_prefix = f"{clean_date}_{p_num}"
    safe_type = sanitize_filename(target_asset.asset_type)
    unique_name = f"{global_prefix}_{target_asset.id}_{safe_type}"

    cropped_files: List[str] = []
    if target_asset.shape_type == "irregular" and target_asset.polygon and len(target_asset.polygon) >= 3:
        cropped = crop_polygon_rgba(image, target_asset.polygon, padding_ratio=padding_ratio)
        sub_img_path = visual_dir / f"{target_asset.id}_{safe_type}.png"
        global_img_path = visual_dir / f"{unique_name}.png"
        root_img_path = output_dir / f"{target_asset.id}.png"
        cropped.save(sub_img_path, format="PNG")
        _link_or_copy(sub_img_path, global_img_path, overwrite=True)
        _link_or_copy(sub_img_path, root_img_path, overwrite=True)
        cropped_files.extend([global_img_path.name, sub_img_path.name, root_img_path.name])
    elif target_asset.box:
        cropped = crop_rectangle(
            image,
            target_asset.box,
            padding_ratio=padding_ratio,
            auto_trim_text=(auto_trim_text and target_asset.asset_type == "photo"),
        )
        sub_img_path = visual_dir / f"{target_asset.id}_{safe_type}.jpg"
        global_img_path = visual_dir / f"{unique_name}.jpg"
        root_img_path = output_dir / f"{target_asset.id}.jpg"
        cropped.convert("RGB").save(sub_img_path, format="JPEG", quality=95)
        _link_or_copy(sub_img_path, global_img_path, overwrite=True)
        _link_or_copy(sub_img_path, root_img_path, overwrite=True)
        cropped_files.extend([global_img_path.name, sub_img_path.name, root_img_path.name])
    else:
        raise ValueError(f"시각 자산 '{asset_id}'에 크롭 가능한 좌표(box/polygon)가 없습니다.")

    text_res = save_page_text_assets(page_result, output_dir)
    ov_name = _save_debug_overlay(image, page_result, output_dir)

    saved_files = [*cropped_files, *text_res.get("saved_files", [])]
    if ov_name:
        saved_files.append(ov_name)

    return {
        "output_dir": str(output_dir),
        "asset_id": asset_id,
        "removed_files": removed_files,
        "saved_files": saved_files,
    }


def delete_single_visual_asset(
    page_result: PageLayoutResult,
    asset_id: str,
    output_dir: Path,
    *,
    image: Optional[Image.Image] = None,
) -> Dict[str, Any]:
    """
    다른 시각 자산·독립 요소를 보존하면서 지정한 `asset_id` 1건만 메타데이터·연계 기사·크롭 파일에서 삭제하고
    텍스트·캡션 매니페스트·CMS·디버그 오버레이를 일관되게 갱신합니다.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    updated_visuals = [va for va in page_result.visual_assets if va.id != asset_id]
    updated_articles = [
        art.model_copy(
            update={
                "attached_image_ids": [
                    img_id for img_id in (art.attached_image_ids or []) if img_id != asset_id
                ]
            }
        )
        if asset_id in (art.attached_image_ids or [])
        else art
        for art in page_result.articles
    ]
    updated_page = page_result.model_copy(
        update={
            "visual_assets": updated_visuals,
            "articles": updated_articles,
        }
    )

    removed_files = _remove_visual_asset_files(output_dir, asset_id)
    text_res = save_page_text_assets(updated_page, output_dir)
    saved_files = list(text_res.get("saved_files", []))

    if image is not None:
        ov_name = _save_debug_overlay(image, updated_page, output_dir)
        if ov_name:
            saved_files.append(ov_name)

    return {
        "output_dir": str(output_dir),
        "asset_id": asset_id,
        "page_result": updated_page,
        "removed_files": removed_files,
        "saved_files": saved_files,
    }
