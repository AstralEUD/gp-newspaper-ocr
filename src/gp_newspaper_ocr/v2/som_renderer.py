"""V2 Stage 1-B: Set-of-Mark (SoM) 오버레이 렌더링, VLM 기사/읽기순서 그룹핑 및 Stage-2 크롭 매니페스트 생성.

Stage 1-A(PP-DocLayoutV4 + 괘선 + 시각자산 검증)의 블록들 위에 고대비 번호 마크([T01], [B01], [V01], [C01], [A01])를
시각화한 뒤:
1. VLM(Qwen4-35B-A3B / Qwen3.8-Flash-Next / Qwen3.8-27B) 또는 기하학적 폴백 그루퍼로 L자형/다단 기사 블록을 Article/LayoutSegment로 묶고
   가로/세로쓰기(text_direction), 읽기 순서, 사진-캡션 연결, 제호/광고(StandaloneContent)를 판별합니다.
2. 확정된 레이아웃을 기준으로 고해상도 세그먼트 크롭(장문 다단 타일 분할 포함), 독립 요소 크롭, 캡션 문맥 크롭을
   `staging_dir/crops`에 저장하고 `stage1b_layout.json` 및 `crops_manifest.json`을 생성합니다.
"""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field, field_validator

from gp_newspaper_ocr.v2.config_v2 import QWEN4_MOE_FP8
from gp_newspaper_ocr.models.schemas import (
    Article,
    Box,
    ImageAsset,
    LayoutSegment,
    PageLayoutResult,
    StandaloneContent,
    normalize_issue_date,
)
from gp_newspaper_ocr.v2.stage1_layout import (
    DetectedLayoutBlock,
    V2Stage1AResult,
    _box_containment_ratio,
    calculate_box_iou,
    denormalize_box,
    parse_json_model,
)

_box_containment = _box_containment_ratio

logger = logging.getLogger(__name__)

SoMCategory = Literal["title", "body", "visual", "caption", "ad_or_header"]

_TITLE_LABELS = frozenset({"doc_title", "paragraph_title", "title", "sub_title", "headline"})
_BODY_LABELS = frozenset(
    {"text", "abstract", "algorithm", "content", "formula", "reference", "reference_content", "table", "list"}
)
_VISUAL_LABELS = frozenset({"image", "photo", "cartoon", "illustration", "chart", "figure", "picture"})
_CAPTION_LABELS = frozenset({"figure_title", "vision_footnote", "caption", "footnote", "formula_number", "table_title"})
_AD_HEADER_LABELS = frozenset(
    {"header", "footer", "aside_text", "number", "seal", "advertisement", "announcement", "masthead", "page_number"}
)

_CATEGORY_STYLE: Dict[SoMCategory, Tuple[str, Tuple[int, int, int]]] = {
    "title": ("T", (211, 47, 47)),       # Crimson Red
    "body": ("B", (25, 118, 210)),       # Royal Blue
    "visual": ("V", (46, 125, 50)),      # Emerald Green
    "caption": ("C", (123, 31, 162)),    # Deep Purple
    "ad_or_header": ("A", (230, 81, 0)), # Deep Orange
}


# ---------------------------------------------------------------------------
# Pydantic 데이터 모델
# ---------------------------------------------------------------------------


class SoMMark(BaseModel):
    """Set-of-Mark 오버레이 상의 개별 번호 블록 마크."""

    mark_id: str = Field(..., description="고유 마크 ID (예: 'T01', 'B01', 'V01', 'C01', 'A01')")
    block_id: str = Field(..., description="원본 Stage 1-A 블록 ID")
    category: SoMCategory = Field(..., description="마크 범주")
    box: Box = Field(..., description="정규화 경계 상자 (0~1000)")
    reading_order: int = Field(0, description="Stage 1-A 추정 읽기 순서")


class V2Stage1BArticleGroup(BaseModel):
    """VLM Stage 1-B 기사 그룹핑 응답 항목."""

    id: str = Field(..., description="기사 ID (예: 'art_01')")
    headline: str = Field("(제목 없음)", description="기사 표제")
    subtitle: Optional[str] = Field(None, description="기사 부제")
    byline: Optional[str] = Field(None, description="기자명/필자")
    category: Optional[str] = Field(None, description="기사 분류 (보도/사설/학술/문예/단신 등)")
    text_direction: Literal["horizontal", "vertical"] = Field(
        "horizontal", description="기사 조판 방향 ('horizontal' 또는 'vertical')"
    )
    mark_ids: List[str] = Field(
        default_factory=list, description="기사를 구성하는 SoM 마크 ID 목록 (읽기 순서대로)"
    )
    attached_visual_mark_ids: List[str] = Field(
        default_factory=list, description="이 기사에 종속된 시각 자산 마크 ID 목록 (예: ['V01'])"
    )

    @field_validator("text_direction", mode="before")
    @classmethod
    def _norm_dir(cls, v: Any) -> str:
        s = str(v or "").lower().strip()
        if "vertical" in s or "세로" in s or "종" in s:
            return "vertical"
        return "horizontal"

    @field_validator("headline", mode="before")
    @classmethod
    def _norm_hl(cls, v: Any) -> str:
        txt = str(v or "").strip()
        return txt if txt else "(제목 없음)"


class V2Stage1BStandaloneGroup(BaseModel):
    """VLM Stage 1-B 독립 요소(제호/광고/공고 등) 그룹핑 응답 항목."""

    id: str = Field(..., description="독립 요소 ID (예: 'masthead', 'ad_01', 'ann_01')")
    content_type: Literal["advertisement", "announcement", "masthead", "editorial_note", "other"] = Field(
        "advertisement", description="독립 요소 유형"
    )
    title: Optional[str] = Field(None, description="광고주 명/공고 제목/제호명")
    mark_ids: List[str] = Field(default_factory=list, description="구성하는 SoM 마크 ID 목록")
    box_2d: Optional[List[int]] = Field(
        None, description="SoM 마크가 없는 광고/테두리 박스인 경우 [ymin, xmin, ymax, xmax] (0~1000)"
    )


class V2VisualLink(BaseModel):
    """VLM Stage 1-B 시각 자산과 캡션 연결 정보."""

    mark_id: str = Field(..., description="시각 자산 마크 ID (예: 'V01')")
    asset_type: Literal["photo", "cartoon", "illustration", "chart", "other"] = Field(
        "photo", description="시각 자산 유형"
    )
    caption_mark_ids: List[str] = Field(
        default_factory=list, description="연결된 캡션 마크 ID 목록 (예: ['C01'])"
    )
    caption: Optional[str] = Field(None, description="보이는 캡션 텍스트 원문")


class V2Stage1BGroupingSchema(BaseModel):
    """VLM Stage 1-B Guided JSON 출력 스키마."""

    issue_date: Optional[str] = Field(None, description="발행일 (YYYY-MM-DD)")
    page_num: Optional[int] = Field(None, description="지면 번호")
    issue_number: Optional[str] = Field(None, description="발행 호수 (예: '제1호')")
    masthead: Optional[str] = Field(None, description="신문 제호명")
    articles: List[V2Stage1BArticleGroup] = Field(default_factory=list)
    standalone_contents: List[V2Stage1BStandaloneGroup] = Field(default_factory=list)
    visual_links: List[V2VisualLink] = Field(default_factory=list)

    @field_validator("issue_date", mode="before")
    @classmethod
    def _norm_date(cls, v: Any) -> Optional[str]:
        return normalize_issue_date(v)

    @field_validator("page_num", mode="before")
    @classmethod
    def _norm_pnum(cls, v: Any) -> Optional[int]:
        if v is None:
            return None
        if isinstance(v, int):
            return v
        m = re.search(r"\d+", str(v))
        return int(m.group(0)) if m else None


# ---------------------------------------------------------------------------
# SoM 오버레이 렌더링
# ---------------------------------------------------------------------------


def _map_label_to_som_category(label: str) -> SoMCategory:
    low = (label or "").strip().lower()
    if low in _TITLE_LABELS:
        return "title"
    if low in _VISUAL_LABELS:
        return "visual"
    if low in _CAPTION_LABELS:
        return "caption"
    if low in _AD_HEADER_LABELS:
        return "ad_or_header"
    if low in _BODY_LABELS:
        return "body"
    if "title" in low or "head" in low:
        return "title"
    if "ad" in low or "header" in low or "footer" in low or "aside" in low:
        return "ad_or_header"
    return "body"


def _load_som_font(size: int) -> Any:
    sz = max(12, int(size))
    candidates = (
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("C:/Windows/Fonts/malgunbd.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"),
    )
    for cand in candidates:
        if cand.is_file():
            try:
                return ImageFont.truetype(str(cand), size=sz)
            except Exception:
                continue
    return ImageFont.load_default()


def render_som_overlay(
    image: Image.Image,
    stage1a: V2Stage1AResult,
    max_dim: int = 2400,
) -> Tuple[Image.Image, List[SoMMark]]:
    """Stage 1-A 블록들을 색상 테두리와 고대비 번호 알약([T01], [B01], [V01], [C01], [A01])으로 렌더링합니다."""
    canvas = image.convert("RGB")
    if canvas is image:
        canvas = image.copy()
    w, h = canvas.size
    if max_dim > 0 and max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        resized = canvas.resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            Image.Resampling.LANCZOS,
        )
        canvas.close()
        canvas = resized
        w, h = canvas.size

    draw = ImageDraw.Draw(canvas)
    line_w = max(2, min(4, int(round(max(w, h) / 700.0))))
    font_sz = max(12, min(22, int(round(max(w, h) / 115.0))))
    font = _load_som_font(font_sz)

    sorted_blocks = sorted(
        stage1a.blocks,
        key=lambda b: (b.reading_order, b.box.ymin, b.box.xmin),
    )

    counters: Dict[SoMCategory, int] = {
        "title": 0,
        "body": 0,
        "visual": 0,
        "caption": 0,
        "ad_or_header": 0,
    }
    som_marks: List[SoMMark] = []
    placed_pills: List[Tuple[int, int, int, int]] = []

    def _draw_pill(
        l: int,
        t: int,
        r: int,
        b: int,
        mark_id: str,
        color: Tuple[int, int, int],
        cat: SoMCategory,
    ) -> None:
        tag = f"[{mark_id}]"
        try:
            tb = draw.textbbox((0, 0), tag, font=font)
            tw = max(12, tb[2] - tb[0])
            th = max(10, tb[3] - tb[1])
        except Exception:
            tw, th = len(tag) * max(7, font_sz // 2), font_sz + 2

        pad_x, pad_y = 4, 2
        pw = tw + 2 * pad_x
        ph = th + 2 * pad_y
        box_h = b - t

        # 얇은 제목/캡션 박스 내부 글자를 가리지 않도록 박스 바깥 상단/우상단을 우선 시도
        if cat in ("title", "caption", "ad_or_header") or box_h < ph * 2.4:
            candidates = [
                (l, max(2, t - ph - 2)) if t >= ph + 4 else (l + 2, t + 2),
                (max(2, r - pw), max(2, t - ph - 2)) if t >= ph + 4 else (max(2, r - pw - 2), t + 2),
                (max(2, l - pw - 2), t) if l >= pw + 4 else (min(max(2, w - pw - 2), r + 2), t),
                (l + 2, t + 2),
            ]
        else:
            candidates = [
                (l + 2, t + 2),
                (l, max(2, t - ph - 2)),
                (max(2, r - pw - 2), t + 2),
                (l + 2, max(2, b - ph - 2)),
            ]
        chosen = candidates[0]
        for cx, cy in candidates:
            cx = max(2, min(cx, max(2, w - pw - 2)))
            cy = max(2, min(cy, max(2, h - ph - 2)))
            rect = (cx, cy, cx + pw, cy + ph)
            if not any(
                not (rect[2] < ex[0] or rect[0] > ex[2] or rect[3] < ex[1] or rect[1] > ex[3])
                for ex in placed_pills
            ):
                chosen = (cx, cy)
                break
        else:
            cx, cy = candidates[0]
            cx = max(2, min(cx, max(2, w - pw - 2)))
            cy = max(2, min(cy, max(2, h - ph - 2)))
            for _ in range(5):
                rect = (cx, cy, cx + pw, cy + ph)
                if not any(
                    not (rect[2] < ex[0] or rect[0] > ex[2] or rect[3] < ex[1] or rect[1] > ex[3])
                    for ex in placed_pills
                ):
                    break
                cy = min(max(2, h - ph - 2), cy + ph + 2)
            chosen = (cx, cy)

        px0, py0 = chosen
        pill_rect = (px0, py0, px0 + pw, py0 + ph)
        placed_pills.append(pill_rect)
        draw.rectangle(list(pill_rect), fill=color, outline=(255, 255, 255), width=1)
        draw.text((px0 + pad_x, py0 + pad_y - 1), tag, fill=(255, 255, 255), font=font)

    for blk in sorted_blocks:
        cat = _map_label_to_som_category(blk.label)
        counters[cat] += 1
        prefix, color = _CATEGORY_STYLE[cat]
        mark_id = f"{prefix}{counters[cat]:02d}"

        l, t, r, b = denormalize_box(blk.box, w, h, padding_ratio=0.0)
        draw.rectangle([l, t, r, b], outline=color, width=line_w)
        _draw_pill(l, t, r, b, mark_id, color, cat)

        som_marks.append(
            SoMMark(
                mark_id=mark_id,
                block_id=blk.block_id,
                category=cat,
                box=blk.box,
                reading_order=blk.reading_order,
            )
        )

    return canvas, som_marks


# ---------------------------------------------------------------------------
# VLM Stage 1-B 기사/읽기순서 그룹핑 + 기하학적 폴백
# ---------------------------------------------------------------------------


_STAGE1B_GROUPING_SYSTEM_PROMPT = """당신은 1950년대~2000년대 한국 대학신문 지면의 Set-of-Mark(SoM) 오버레이 이미지를 해석하여
논리적인 기사(Article), 시각 자산(ImageAsset), 독립 요소(StandaloneContent)로 완벽히 구조화하는 레이아웃 아키텍트입니다.

이미지 위에는 다음과 같은 번호 마크들이 표시되어 있습니다:
- 빨간색 `[T01], [T02]...`: 제목(표제/부제) 블록
- 파란색 `[B01], [B02]...`: 본문 텍스트 블록
- 초록색 `[V01], [V02]...`: 사진/삽화/만화/도표 블록
- 보라색 `[C01], [C02]...`: 사진 캡션 블록
- 주황색 `[A01], [A02]...`: 제호/헤더/푸터/광고/공고 블록

엄격한 그룹핑 규칙:
1. [100% 마크 커버 · 기사 누락 금지]
   - 지면의 모든 기사(`[T..]`, `[B..]`)를 빠짐없이 `articles`(`art_01`, `art_02`, ...)로 묶으십시오. 작은 1단 단신·칼럼·시도 절대 누락하지 마십시오.
   - L자형/계단형/다단 기사는 기사의 실제 읽기 순서대로 `mark_ids`를 나열하십시오 (예: `["T01", "T02", "B01", "B02", "B03"]`).
2. [가로쓰기 vs 세로쓰기 정밀 판별 (`text_direction`)]
   - 세로쓰기(글자가 위→아래, 열이 우→좌 진행): `text_direction: "vertical"`. 각 단 내에서 우측 열 마크부터 좌측 열 마크 순으로 `mark_ids`를 배열하십시오.
   - 가로쓰기(글자가 좌→우, 행이 위→아래 진행): `text_direction: "horizontal"`. 좌→우, 위→아래 순으로 `mark_ids`를 배열하십시오.
3. [시각 자산 및 캡션 연결 (`visual_links`, `attached_visual_mark_ids`)]
   - 모든 `[V..]` 마크를 `visual_links`에 등록하고, 해당 기사의 `attached_visual_mark_ids`에 연결하십시오.
   - 각 `[V..]` 바로 아래/옆의 `[C..]` 마크를 `caption_mark_ids`에 연결하고 이미지에 보이는 캡션 텍스트를 `caption`에 적으십시오.
4. [독립 요소 분리 (`standalone_contents`)]
   - 신문 제호(`masthead`, 페이지당 최대 1건), 상단 호수/발행일 바(`other`), 하단/측면 상업 광고(`advertisement`), 공고(`announcement`), 편집후기(`editorial_note`)를 `standalone_contents`로 분리하십시오.
   - 만약 하단 광고 등이 SoM 마크로 잡히지 않고 테두리 박스만 보인다면 `box_2d: [ymin, xmin, ymax, xmax]`를 지정하십시오."""


def _empty_usage() -> Dict[str, int]:
    return {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}


def _union_boxes(boxes: Sequence[Box]) -> Optional[Box]:
    valid = [b for b in boxes if b is not None]
    if not valid:
        return None
    return Box(
        ymin=min(b.ymin for b in valid),
        xmin=min(b.xmin for b in valid),
        ymax=max(b.ymax for b in valid),
        xmax=max(b.xmax for b in valid),
    )


def _box_center(b: Box) -> Tuple[float, float]:
    return (0.5 * (b.xmin + b.xmax), 0.5 * (b.ymin + b.ymax))


def _box_edge_distance(a: Box, b: Box) -> float:
    dx = max(0.0, max(a.xmin, b.xmin) - min(a.xmax, b.xmax))
    dy = max(0.0, max(a.ymin, b.ymin) - min(a.ymax, b.ymax))
    return math.hypot(dx, dy)


def _horizontal_overlap_ratio(a: Box, b: Box) -> float:
    ov = max(0.0, min(a.xmax, b.xmax) - max(a.xmin, b.xmin))
    denom = max(1.0, min(a.xmax - a.xmin, b.xmax - b.xmin))
    return ov / denom


def _vertical_overlap_ratio(a: Box, b: Box) -> float:
    ov = max(0.0, min(a.ymax, b.ymax) - max(a.ymin, b.ymin))
    denom = max(1.0, min(a.ymax - a.ymin, b.ymax - b.ymin))
    return ov / denom


def _dedup_masthead_standalones(items: List[StandaloneContent]) -> List[StandaloneContent]:
    mh_indices = [i for i, sc in enumerate(items) if sc.content_type == "masthead" and sc.box is not None]
    if len(mh_indices) <= 1:
        return items

    def _score(idx: int) -> float:
        b = items[idx].box
        if b is None:
            return 0.0
        w = max(1.0, b.xmax - b.xmin)
        h = max(1.0, b.ymax - b.ymin)
        bonus = 2.0 if h >= 45.0 else 0.4
        return w * h * bonus

    keep = max(mh_indices, key=_score)
    out: List[StandaloneContent] = []
    for i, sc in enumerate(items):
        if i in mh_indices and i != keep:
            out.append(sc.model_copy(update={"content_type": "other"}))
        else:
            out.append(sc)
    return out


def _crosses_strong_h_rule(
    y_top: float,
    y_bot: float,
    x_lo: float,
    x_hi: float,
    strong_h_rules: Sequence[Tuple[float, float, float, float]],
) -> bool:
    if y_bot <= y_top + 10.0:
        return False
    span = max(1.0, x_hi - x_lo)
    for hy0, hx0, hy1, hx1 in strong_h_rules:
        hy = 0.5 * (hy0 + hy1)
        if (y_top + 6.0) < hy < (y_bot - 6.0):
            ov = max(0.0, min(x_hi, hx1) - max(x_lo, hx0))
            if ov >= min(45.0, span * 0.45):
                return True
    return False


def _infer_text_direction(marks: Sequence[SoMMark]) -> Literal["horizontal", "vertical"]:
    if not marks:
        return "horizontal"
    vert_votes = 0.0
    horiz_votes = 0.0
    for m in marks:
        bw = max(1.0, m.box.xmax - m.box.xmin)
        bh = max(1.0, m.box.ymax - m.box.ymin)
        area = bw * bh
        if m.category == "body":
            if (bh / bw) >= 2.0 and bw <= 240.0:
                vert_votes += area
            elif (bw / bh) >= 1.25:
                horiz_votes += area
            else:
                # 정방형에 가까운 다단 컬럼은 너비가 좁으면 세로쓰기 가능성 반영
                if bw <= 155.0:
                    vert_votes += area * 0.6
                else:
                    horiz_votes += area * 0.6
    return "vertical" if vert_votes > horiz_votes else "horizontal"


def _sort_marks_reading_order(
    marks: Sequence[SoMMark],
    text_direction: Literal["horizontal", "vertical"],
) -> List[SoMMark]:
    titles = [m for m in marks if m.category == "title"]
    others = [m for m in marks if m.category != "title"]
    titles_sorted = sorted(titles, key=lambda m: (round(m.box.ymin / 15.0), m.box.xmin))
    if text_direction == "vertical":
        # 한국 신문 종서: 상단 티어 -> 하단 티어, 동일 티어 내에서는 우측 열 -> 좌측 열
        others_sorted = sorted(others, key=lambda m: (round(m.box.ymin / 80.0), -m.box.xmax, m.box.ymin))
    else:
        others_sorted = sorted(others, key=lambda m: (round(m.box.ymin / 45.0), m.box.xmin, m.box.ymin))
    return [*titles_sorted, *others_sorted]


def _fallback_geometric_grouping(
    som_marks: List[SoMMark],
    stage1a: V2Stage1AResult,
    page_hints: Optional[Dict[str, Any]] = None,
) -> PageLayoutResult:
    """VLM 미사용(None/mock/실패) 시 괘선 티어 및 공간 근접성 기반 결정론적 기사 그룹핑 폴백."""
    hints = page_hints or {}
    block_by_id: Dict[str, DetectedLayoutBlock] = {b.block_id: b for b in stage1a.blocks}
    strong_h_rules = [
        r for r in stage1a.rule_lines.horizontal_lines if (r[3] - r[1]) >= 150.0
    ]

    titles = [m for m in som_marks if m.category == "title"]
    bodies = [m for m in som_marks if m.category == "body"]
    visuals = [m for m in som_marks if m.category == "visual"]
    captions = [m for m in som_marks if m.category == "caption"]
    ad_headers = [m for m in som_marks if m.category == "ad_or_header"]

    # 1. 독립 요소 (StandaloneContent)
    standalones: List[StandaloneContent] = []
    ad_idx = 0
    other_idx = 0
    has_masthead = False
    for m in sorted(ad_headers, key=lambda x: (x.box.ymin, x.box.xmin)):
        bw = m.box.xmax - m.box.xmin
        bh = m.box.ymax - m.box.ymin
        if m.box.ymin < 145.0 and bw >= 150.0 and bh >= 35.0 and not has_masthead:
            has_masthead = True
            standalones.append(
                StandaloneContent(
                    id="masthead",
                    content_type="masthead",
                    title=hints.get("masthead"),
                    box=m.box,
                )
            )
        elif m.box.ymin >= 600.0 and (bw * bh) >= 1800.0:
            ad_idx += 1
            standalones.append(
                StandaloneContent(
                    id=f"ad_{ad_idx:02d}",
                    content_type="advertisement",
                    box=m.box,
                )
            )
        else:
            other_idx += 1
            standalones.append(
                StandaloneContent(
                    id=f"header_{other_idx:02d}" if m.box.ymin < 150.0 else f"other_{other_idx:02d}",
                    content_type="other",
                    box=m.box,
                )
            )

    # 하단 폐쇄 테두리 박스 중 기존 기사/사진/독립요소로 덮이지 않은 광고 박스 복원
    non_ad_boxes = [m.box for m in (*titles, *bodies, *visuals)]
    for eb in stage1a.rule_lines.enclosed_boxes:
        if eb.ymin < 680.0:
            continue
        if any(
            calculate_box_iou(eb, sc.box) >= 0.45 or _box_containment(eb, sc.box) >= 0.65
            for sc in standalones
            if sc.box is not None
        ):
            continue
        if any(calculate_box_iou(eb, nb) >= 0.55 for nb in non_ad_boxes):
            continue
        ad_idx += 1
        standalones.append(
            StandaloneContent(
                id=f"ad_{ad_idx:02d}",
                content_type="advertisement",
                box=eb,
            )
        )

    standalones = _dedup_masthead_standalones(standalones)

    # 2. 시각 자산 + 캡션 매칭
    visual_assets: List[ImageAsset] = []
    vis_mark_to_asset_id: Dict[str, str] = {}
    cap_by_vis_id: Dict[str, str] = {}
    cap_boxes_by_vis_id: Dict[str, List[Box]] = {}

    for i, vm in enumerate(sorted(visuals, key=lambda x: (x.box.ymin, x.box.xmin)), start=1):
        asset_id = f"img_{i:02d}"
        vis_mark_to_asset_id[vm.mark_id] = asset_id
        orig = block_by_id.get(vm.block_id)
        atype_raw = (orig.asset_type_hint if orig else None) or (orig.label if orig else "photo")
        if atype_raw not in {"photo", "cartoon", "illustration", "chart", "other"}:
            atype_raw = "chart" if atype_raw == "chart" else "photo"
        visual_assets.append(
            ImageAsset(
                id=asset_id,
                asset_type=atype_raw,  # type: ignore[arg-type]
                shape_type="irregular" if (orig and orig.polygon and len(orig.polygon) >= 3) else "rectangle",
                box=vm.box,
                polygon=orig.polygon if orig else None,
                caption=orig.caption_hint if orig else None,
            )
        )

    for cm in captions:
        if not visuals:
            break
        best_vm: Optional[SoMMark] = None
        best_score = float("inf")
        for vm in visuals:
            dist = _box_edge_distance(cm.box, vm.box)
            hov = _horizontal_overlap_ratio(cm.box, vm.box)
            # 바로 아래 캡션 우대
            below_bonus = -20.0 if (cm.box.ymin >= vm.box.ymax - 8.0 and hov >= 0.35) else 0.0
            score = dist + below_bonus
            if dist <= 85.0 and score < best_score:
                best_score = score
                best_vm = vm
        if best_vm is not None:
            aid = vis_mark_to_asset_id[best_vm.mark_id]
            cap_boxes_by_vis_id.setdefault(aid, []).append(cm.box)
            orig_c = block_by_id.get(cm.block_id)
            if orig_c and orig_c.caption_hint and not cap_by_vis_id.get(aid):
                cap_by_vis_id[aid] = orig_c.caption_hint

    if cap_by_vis_id:
        visual_assets = [
            va.model_copy(update={"caption": cap_by_vis_id[va.id]}) if va.id in cap_by_vis_id and not va.caption else va
            for va in visual_assets
        ]
    for va in visual_assets:
        if va.id in cap_boxes_by_vis_id:
            object.__setattr__(va, "_caption_boxes", cap_boxes_by_vis_id[va.id])

    # 3. 제목 시드 병합 (인접 주제목+부제목) & 본문 블록 할당
    title_groups: List[List[SoMMark]] = []
    for tm in sorted(titles, key=lambda x: (x.box.ymin, x.box.xmin)):
        merged = False
        for grp in title_groups:
            ref = grp[-1]
            hov = _horizontal_overlap_ratio(tm.box, ref.box)
            dy = tm.box.ymin - ref.box.ymax
            if -8.0 <= dy <= 28.0 and hov >= 0.45:
                grp.append(tm)
                merged = True
                break
        if not merged:
            title_groups.append([tm])

    article_clusters: List[List[SoMMark]] = [list(g) for g in title_groups]
    cluster_bboxes: List[Box] = [_union_boxes([m.box for m in g]) for g in article_clusters]  # type: ignore[misc]

    unassigned_bodies: List[SoMMark] = []
    for bm in sorted(bodies, key=lambda x: (x.box.ymin, x.box.xmin)):
        best_idx: Optional[int] = None
        best_cost = float("inf")
        bx, by = _box_center(bm.box)

        for idx, tbox in enumerate(cluster_bboxes):
            tx, ty = _box_center(tbox)
            x_lo = min(bm.box.xmin, tbox.xmin)
            x_hi = max(bm.box.xmax, tbox.xmax)
            if _crosses_strong_h_rule(min(bm.box.ymin, tbox.ymin), max(bm.box.ymax, tbox.ymax), x_lo, x_hi, strong_h_rules):
                continue

            hov = _horizontal_overlap_ratio(bm.box, tbox)
            vov = _vertical_overlap_ratio(bm.box, tbox)
            dist = _box_edge_distance(bm.box, tbox)

            # 제목 바로 아래(가로/세로 모두 자연스러움) 또는 세로쓰기 제목 좌측 본문 우대
            if bm.box.ymin >= tbox.ymin - 15.0 and hov >= 0.25 and (bm.box.ymin - tbox.ymax) <= 360.0:
                cost = max(0.0, bm.box.ymin - tbox.ymax) + abs(bx - tx) * 0.25
            elif bm.box.xmax <= tbox.xmin + 20.0 and vov >= 0.25 and (tbox.xmin - bm.box.xmax) <= 320.0:
                cost = max(0.0, tbox.xmin - bm.box.xmax) + abs(by - ty) * 0.35
            elif dist <= 220.0:
                cost = dist + 140.0
            else:
                continue

            if cost < best_cost:
                best_cost = cost
                best_idx = idx

        if best_idx is not None:
            article_clusters[best_idx].append(bm)
        else:
            unassigned_bodies.append(bm)

    # 제목 시드 없이 남은 본문 블록들을 티어/근접도 클러스터링
    orphan_clusters: List[List[SoMMark]] = []
    for bm in unassigned_bodies:
        placed = False
        for ogrp in orphan_clusters:
            obox = _union_boxes([m.box for m in ogrp])
            if obox is None:
                continue
            x_lo = min(bm.box.xmin, obox.xmin)
            x_hi = max(bm.box.xmax, obox.xmax)
            if _crosses_strong_h_rule(min(bm.box.ymin, obox.ymin), max(bm.box.ymax, obox.ymax), x_lo, x_hi, strong_h_rules):
                continue
            if _box_edge_distance(bm.box, obox) <= 55.0:
                ogrp.append(bm)
                placed = True
                break
        if not placed:
            orphan_clusters.append([bm])

    article_clusters.extend(orphan_clusters)

    # 4. Article 모델 생성 및 시각 자산 연결
    raw_articles: List[Tuple[Box, Article]] = []
    for grp in article_clusters:
        if not grp:
            continue
        t_dir = _infer_text_direction(grp)
        ordered_marks = _sort_marks_reading_order(grp, t_dir)
        segs = [LayoutSegment(seq=idx, box=m.box) for idx, m in enumerate(ordered_marks, start=1)]
        ubox = _union_boxes([m.box for m in ordered_marks])
        if ubox is None:
            continue
        raw_articles.append(
            (
                ubox,
                Article(
                    id="art_tmp",
                    headline="(제목 없음)",
                    layout_segments=segs,
                    text_direction=t_dir,
                    body_text="",
                ),
            )
        )

    raw_articles.sort(key=lambda pair: (round(pair[0].ymin / 60.0), pair[0].xmin))
    articles: List[Article] = []
    for idx, (_ub, art) in enumerate(raw_articles, start=1):
        articles.append(art.model_copy(update={"id": f"art_{idx:02d}"}))

    # 각 시각 자산을 가장 근접/중첩된 기사 1건에 연결
    if articles and visual_assets:
        attached_map: Dict[str, List[str]] = {a.id: [] for a in articles}
        for va in visual_assets:
            if va.box is None:
                continue
            best_art_id: Optional[str] = None
            best_dist = float("inf")
            for art in articles:
                for seg in art.layout_segments:
                    d = _box_edge_distance(va.box, seg.box)
                    if d < best_dist:
                        best_dist = d
                        best_art_id = art.id
            if best_art_id is not None and best_dist <= 85.0:
                attached_map[best_art_id].append(va.id)

        articles = [
            a.model_copy(update={"attached_image_ids": attached_map.get(a.id, [])})
            for a in articles
        ]

    return PageLayoutResult(
        issue_date=hints.get("issue_date"),
        page_num=hints.get("page_num"),
        issue_number=hints.get("issue_number"),
        masthead=hints.get("masthead"),
        articles=articles,
        visual_assets=visual_assets,
        standalone_contents=standalones,
    )


def _convert_vlm_grouping_to_page_layout(
    grouped: V2Stage1BGroupingSchema,
    som_marks: List[SoMMark],
    stage1a: V2Stage1AResult,
    page_hints: Optional[Dict[str, Any]] = None,
) -> PageLayoutResult:
    hints = page_hints or {}
    mark_by_id: Dict[str, SoMMark] = {m.mark_id: m for m in som_marks}
    block_by_id: Dict[str, DetectedLayoutBlock] = {b.block_id: b for b in stage1a.blocks}

    # 시각 자산 구성 (VLM visual_links 우선 + 누락된 V* 마크 자동 보전)
    visual_assets: List[ImageAsset] = []
    vmark_to_asset_id: Dict[str, str] = {}
    vis_counter = 0

    for vl in grouped.visual_links:
        vm = mark_by_id.get(vl.mark_id)
        if vm is None or vm.mark_id in vmark_to_asset_id:
            continue
        vis_counter += 1
        aid = f"img_{vis_counter:02d}"
        vmark_to_asset_id[vm.mark_id] = aid
        orig = block_by_id.get(vm.block_id)
        cap_marks = [mark_by_id[cid] for cid in vl.caption_mark_ids if cid in mark_by_id]
        cap_txt = (vl.caption or "").strip() or (orig.caption_hint if orig else None)
        if not cap_txt:
            for cm in cap_marks:
                orig_cm = block_by_id.get(cm.block_id)
                if orig_cm and orig_cm.caption_hint:
                    cap_txt = orig_cm.caption_hint.strip()
                    break
        va = ImageAsset(
            id=aid,
            asset_type=vl.asset_type,
            shape_type="irregular" if (orig and orig.polygon and len(orig.polygon) >= 3) else "rectangle",
            box=vm.box,
            polygon=orig.polygon if orig else None,
            caption=cap_txt,
            context_text=orig.description_ko if orig else None,
        )
        if cap_marks:
            object.__setattr__(va, "_caption_boxes", [cm.box for cm in cap_marks])
        visual_assets.append(va)

    for m in som_marks:
        if m.category == "visual" and m.mark_id not in vmark_to_asset_id:
            vis_counter += 1
            aid = f"img_{vis_counter:02d}"
            vmark_to_asset_id[m.mark_id] = aid
            orig = block_by_id.get(m.block_id)
            atype = (orig.asset_type_hint if orig else None) or "photo"
            if atype not in {"photo", "cartoon", "illustration", "chart", "other"}:
                atype = "photo"
            visual_assets.append(
                ImageAsset(
                    id=aid,
                    asset_type=atype,  # type: ignore[arg-type]
                    shape_type="irregular" if (orig and orig.polygon and len(orig.polygon) >= 3) else "rectangle",
                    box=m.box,
                    polygon=orig.polygon if orig else None,
                    caption=orig.caption_hint if orig else None,
                    context_text=orig.description_ko if orig else None,
                )
            )

    # 기사 구성
    articles: List[Article] = []
    used_mark_ids: set[str] = set()
    seen_art_ids: set[str] = set()
    for idx, ga in enumerate(grouped.articles, start=1):
        art_id = (ga.id or "").strip() or f"art_{idx:02d}"
        if art_id in seen_art_ids:
            suffix = 2
            while f"{art_id}_{suffix}" in seen_art_ids:
                suffix += 1
            art_id = f"{art_id}_{suffix}"
        seg_boxes: List[Box] = []
        for mid in ga.mark_ids:
            m = mark_by_id.get(mid)
            if m is not None:
                seg_boxes.append(m.box)
                used_mark_ids.add(mid)
        if not seg_boxes:
            continue
        seen_art_ids.add(art_id)
        segs = [LayoutSegment(seq=s_i, box=b) for s_i, b in enumerate(seg_boxes, start=1)]
        attached_ids = [
            vmark_to_asset_id[vmid]
            for vmid in ga.attached_visual_mark_ids
            if vmid in vmark_to_asset_id
        ]
        articles.append(
            Article(
                id=art_id,
                headline=ga.headline,
                subtitle=ga.subtitle,
                byline=ga.byline,
                category=ga.category,
                layout_segments=segs,
                text_direction=ga.text_direction,
                body_text="",
                attached_image_ids=list(dict.fromkeys(attached_ids)),
            )
        )

    # 독립 요소 구성
    standalones: List[StandaloneContent] = []
    seen_sc_ids: set[str] = set()
    for idx, gsc in enumerate(grouped.standalone_contents, start=1):
        sc_id = (gsc.id or "").strip() or f"std_{idx:02d}"
        if sc_id in seen_sc_ids:
            suffix = 2
            while f"{sc_id}_{suffix}" in seen_sc_ids:
                suffix += 1
            sc_id = f"{sc_id}_{suffix}"
        seen_sc_ids.add(sc_id)
        boxes = [mark_by_id[mid].box for mid in gsc.mark_ids if mid in mark_by_id]
        for mid in gsc.mark_ids:
            used_mark_ids.add(mid)
        sc_box = _union_boxes(boxes)
        if sc_box is None and gsc.box_2d and len(gsc.box_2d) == 4:
            sc_box = Box.from_list(gsc.box_2d)
        standalones.append(
            StandaloneContent(
                id=sc_id,
                content_type=gsc.content_type,
                title=gsc.title,
                box=sc_box,
            )
        )
    standalones = _dedup_masthead_standalones(standalones)

    # VLM이 title/body 마크를 누락했을 경우 폴백으로 보전 (단일 기사·단신 누락 방지)
    missed_tb = [
        m for m in som_marks if m.category in {"title", "body"} and m.mark_id not in used_mark_ids
    ]
    if missed_tb:
        if not articles:
            return _fallback_geometric_grouping(som_marks, stage1a, page_hints=hints)
        existing_union_boxes = [
            ub
            for a in articles
            for ub in (_union_boxes([s.box for s in a.layout_segments if s.box is not None]),)
            if ub is not None
        ]
        fb_layout = _fallback_geometric_grouping(missed_tb, stage1a, page_hints=hints)
        used_ids = {a.id for a in articles}
        next_idx = len(articles) + 1
        for fb_art in fb_layout.articles:
            fb_box = _union_boxes([s.box for s in fb_art.layout_segments if s.box is not None])
            if fb_box is None:
                continue
            if any(calculate_box_iou(fb_box, ex) >= 0.50 for ex in existing_union_boxes):
                continue
            cand_id = f"art_{next_idx:02d}"
            while cand_id in used_ids:
                next_idx += 1
                cand_id = f"art_{next_idx:02d}"
            used_ids.add(cand_id)
            next_idx += 1
            articles.append(fb_art.model_copy(update={"id": cand_id}))
            existing_union_boxes.append(fb_box)

    return PageLayoutResult(
        issue_date=grouped.issue_date or hints.get("issue_date"),
        page_num=grouped.page_num if grouped.page_num is not None else hints.get("page_num"),
        issue_number=grouped.issue_number or hints.get("issue_number"),
        masthead=grouped.masthead or hints.get("masthead"),
        articles=articles,
        visual_assets=visual_assets,
        standalone_contents=standalones,
    )


async def group_articles_and_reading_order(
    som_image: Image.Image,
    som_marks: List[SoMMark],
    stage1a: V2Stage1AResult,
    client_pool: Optional[Any] = None,
    model_id: str = QWEN4_MOE_FP8,
    page_hints: Optional[Dict[str, Any]] = None,
    max_tokens: int = 4096,
) -> Tuple[PageLayoutResult, Dict[str, int]]:
    """SoM 오버레이 이미지와 마크 목록을 VLM에 전달해 기사/세그먼트/읽기순서/독립요소를 그룹핑합니다."""
    if not som_marks and not stage1a.rule_lines.enclosed_boxes:
        hints = page_hints or {}
        return (
            PageLayoutResult(
                issue_date=hints.get("issue_date"),
                page_num=hints.get("page_num"),
                issue_number=hints.get("issue_number"),
                masthead=hints.get("masthead"),
            ),
            _empty_usage(),
        )

    if client_pool is None or getattr(client_pool, "mock_mode", False):
        return _fallback_geometric_grouping(som_marks, stage1a, page_hints=page_hints), _empty_usage()

    marks_payload = [
        {
            "mark_id": m.mark_id,
            "category": m.category,
            "box": [
                int(round(m.box.ymin)),
                int(round(m.box.xmin)),
                int(round(m.box.ymax)),
                int(round(m.box.xmax)),
            ],
            "reading_order": m.reading_order,
        }
        for m in som_marks
    ]
    enclosed_payload = [
        [
            int(round(eb.ymin)),
            int(round(eb.xmin)),
            int(round(eb.ymax)),
            int(round(eb.xmax)),
        ]
        for eb in stage1a.rule_lines.enclosed_boxes[:20]
    ]
    hint_json = json.dumps(page_hints or {}, ensure_ascii=False, separators=(",", ":"))

    user_prompt = (
        "첨부된 Set-of-Mark(SoM) 신문 지면 이미지와 아래 마크 목록을 대조하여 모든 기사와 독립 요소, 시각 자산을 "
        "V2Stage1BGroupingSchema JSON으로 그룹핑하십시오.\n\n"
        f"[페이지 힌트]\n{hint_json}\n\n"
        f"[SoM 마크 목록 ({len(marks_payload)}개, 0~1000 ymin/xmin/ymax/xmax)]\n"
        f"{json.dumps(marks_payload, ensure_ascii=False, separators=(',', ':'))}\n\n"
        f"[검출된 폐쇄 테두리 박스 ({len(enclosed_payload)}개, 박스형 광고/공고 참고)]\n"
        f"{json.dumps(enclosed_payload, ensure_ascii=False, separators=(',', ':'))}"
    )

    try:
        raw_json, usage = await client_pool.infer_multimodal_json(
            model=model_id,
            images=[som_image],
            system_prompt=_STAGE1B_GROUPING_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_schema=V2Stage1BGroupingSchema,
            temperature=0.0,
            max_tokens=max_tokens,
        )
        parsed = parse_json_model(raw_json, V2Stage1BGroupingSchema)
        layout = _convert_vlm_grouping_to_page_layout(
            parsed, som_marks, stage1a, page_hints=page_hints
        )
        if not layout.articles and any(m.category in {"title", "body"} for m in som_marks):
            logger.warning("[Stage1B] VLM이 기사를 비워 기하학적 폴백으로 복구합니다.")
            return _fallback_geometric_grouping(som_marks, stage1a, page_hints=page_hints), usage
        return layout, usage
    except Exception as exc:
        logger.warning(f"[Stage1B] VLM 그룹핑 실패, 기하학적 폴백 적용: {exc}")
        return _fallback_geometric_grouping(som_marks, stage1a, page_hints=page_hints), _empty_usage()


# ---------------------------------------------------------------------------
# Stage 2/3용 고해상도 세그먼트 크롭 및 매니페스트 저장
# ---------------------------------------------------------------------------


def _find_ink_valley(profile: np.ndarray, nominal: int, search_radius: int) -> int:
    n = int(len(profile))
    if n <= 0:
        return 0
    nom = max(0, min(n - 1, int(nominal)))
    lo = max(0, nom - max(0, int(search_radius)))
    hi = min(n - 1, nom + max(0, int(search_radius)))
    window = profile[lo : hi + 1]
    min_val = float(window.min())
    best_offset = min(
        (k for k, v in enumerate(window) if float(v) <= min_val + 1e-6),
        key=lambda k: abs((lo + k) - nom),
    )
    return lo + int(best_offset)


def _subtile_crop_by_direction(
    crop: Image.Image,
    text_direction: str = "vertical",
    max_tile_w: int = 1850,
    max_tile_h: int = 1650,
    target_w: int = 1550,
    target_h: int = 1350,
    overlap_px: int = 28,
) -> List[Image.Image]:
    """장문/대형 세그먼트를 잉크 골짜기를 따라 읽기 순서대로 다중 타일 분할합니다."""
    w, h = crop.size
    if w <= max_tile_w and h <= max_tile_h and (w * h) <= 2_400_000:
        return [crop]

    gray_img = crop.convert("L")
    try:
        gray = np.array(gray_img, dtype=np.float32, copy=True)
    finally:
        gray_img.close()
    sample = gray[::4, ::4] if gray.size > 4096 else gray
    bg = float(np.clip(np.percentile(sample, 92), 160.0, 248.0))
    ink_mask = (bg - gray) > max(26.0, bg * 0.16)

    oversize_area = (w * h) > 2_400_000
    n_rows = math.ceil(h / target_h) if (h > max_tile_h or (oversize_area and w <= max_tile_w and h >= w)) else 1
    row_cuts: List[int] = [0]
    row_ink: Optional[np.ndarray] = None
    if n_rows > 1:
        row_ink = ink_mask.mean(axis=1)
        search_r_y = max(20, int((h / n_rows) * 0.18))
        for r_i in range(1, n_rows):
            nom = int(round(h * r_i / n_rows))
            cut = _find_ink_valley(row_ink, nom, search_r_y)
            cut = max(row_cuts[-1] + 50, min(h - 50, cut))
            if row_cuts[-1] < cut < h:
                row_cuts.append(cut)
    row_cuts.append(h)

    is_vertical = (text_direction or "vertical").strip().lower() == "vertical"
    tiles: List[Image.Image] = []
    n_row_bands = len(row_cuts) - 1

    def _compute_col_cuts(mask_slice: np.ndarray, n_cols_target: int) -> List[int]:
        cuts: List[int] = [0]
        if n_cols_target > 1:
            col_ink = mask_slice.mean(axis=0)
            search_r_x = max(20, int((w / n_cols_target) * 0.18))
            for c_i in range(1, n_cols_target):
                nom = int(round(w * c_i / n_cols_target))
                cut = _find_ink_valley(col_ink, nom, search_r_x)
                cut = max(cuts[-1] + 50, min(w - 50, cut))
                if cuts[-1] < cut < w:
                    cuts.append(cut)
        cuts.append(w)
        return cuts

    max_side = max(max_tile_w, max_tile_h)

    def _slice_tile(x0: int, y0: int, x1: int, y1: int) -> Image.Image:
        tile = crop.crop((x0, y0, x1, y1))
        t_max = max(tile.width, tile.height)
        if t_max > max_side:
            scale = max_side / float(t_max)
            resized = tile.resize(
                (max(1, int(round(tile.width * scale))), max(1, int(round(tile.height * scale)))),
                Image.Resampling.LANCZOS,
            )
            tile.close()
            tile = resized
        return tile

    n_cols_global = (
        math.ceil(w / target_w)
        if (w > max_tile_w or (oversize_area and h <= max_tile_h and w > h))
        else 1
    )
    has_clean_tier_gaps = (
        row_ink is not None
        and len(row_cuts) > 2
        and all(float(row_ink[max(0, c - 4) : min(h, c + 5)].mean()) <= 0.005 for c in row_cuts[1:-1])
    )

    # 세로쓰기 단일 단(컬럼) 블록이 2D로 분할될 때 우측 열(상->하) 완료 후 좌측 열(상->하) 순으로 타일 생성
    if is_vertical and n_row_bands > 1 and n_cols_global > 1 and not has_clean_tier_gaps:
        col_cuts = _compute_col_cuts(ink_mask, n_cols_global)
        n_col_bands = len(col_cuts) - 1
        for c_idx in range(n_col_bands - 1, -1, -1):
            x0 = max(0, col_cuts[c_idx] - (overlap_px if c_idx > 0 else 0))
            x1 = min(w, col_cuts[c_idx + 1] + (overlap_px if c_idx + 1 < n_col_bands else 0))
            for r_idx in range(n_row_bands):
                y0 = max(0, row_cuts[r_idx] - (overlap_px if r_idx > 0 else 0))
                y1 = min(h, row_cuts[r_idx + 1] + (overlap_px if r_idx + 1 < n_row_bands else 0))
                tiles.append(_slice_tile(x0, y0, x1, y1))
        return tiles

    for r_idx in range(n_row_bands):
        y0 = max(0, row_cuts[r_idx] - (overlap_px if r_idx > 0 else 0))
        y1 = min(h, row_cuts[r_idx + 1] + (overlap_px if r_idx + 1 < n_row_bands else 0))
        band_ink = ink_mask[y0:y1, :]

        n_cols = math.ceil(w / target_w) if (w > max_tile_w or (oversize_area and h <= max_tile_h and w > h)) else 1
        col_cuts = _compute_col_cuts(band_ink, n_cols)

        n_col_bands = len(col_cuts) - 1
        col_order = range(n_col_bands - 1, -1, -1) if is_vertical else range(n_col_bands)
        for c_idx in col_order:
            x0 = max(0, col_cuts[c_idx] - (overlap_px if c_idx > 0 else 0))
            x1 = min(w, col_cuts[c_idx + 1] + (overlap_px if c_idx + 1 < n_col_bands else 0))
            tiles.append(_slice_tile(x0, y0, x1, y1))

    return tiles


def _crop_caption_context(
    src_img: Image.Image,
    box: Box,
    max_dimension: int = 1024,
    caption_boxes: Optional[Sequence[Box]] = None,
) -> Optional[Image.Image]:
    bw = max(1.0, box.xmax - box.xmin)
    bh = max(1.0, box.ymax - box.ymin)
    pad_side = min(35.0, max(12.0, bw * 0.12))
    pad_top = min(40.0, max(14.0, bh * 0.25))
    pad_bottom = min(120.0, max(35.0, bh * 0.35))
    ymin_e = max(0.0, box.ymin - pad_top)
    xmin_e = max(0.0, box.xmin - pad_side)
    ymax_e = min(1000.0, box.ymax + pad_bottom)
    xmax_e = min(1000.0, box.xmax + pad_side)

    if caption_boxes:
        union_cap = _union_boxes([box, *caption_boxes])
        if union_cap is not None:
            ymin_e = max(0.0, min(ymin_e, union_cap.ymin - 8.0))
            xmin_e = max(0.0, min(xmin_e, union_cap.xmin - 8.0))
            ymax_e = min(1000.0, max(ymax_e, union_cap.ymax + 10.0))
            xmax_e = min(1000.0, max(xmax_e, union_cap.xmax + 8.0))

    expanded = Box(
        ymin=ymin_e,
        xmin=xmin_e,
        ymax=ymax_e,
        xmax=xmax_e,
    )
    w, h = src_img.size
    left, top, right, bottom = denormalize_box(expanded, w, h, padding_ratio=0.0)
    if (right - left) < 12 or (bottom - top) < 12:
        return None
    crop = src_img.crop((left, top, right, bottom))
    cur_max = max(crop.width, crop.height)
    if cur_max > max_dimension:
        scale = max_dimension / float(cur_max)
        resized = crop.resize(
            (max(1, int(round(crop.width * scale))), max(1, int(round(crop.height * scale)))),
            Image.Resampling.LANCZOS,
        )
        crop.close()
        crop = resized
    return crop


def _safe_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-]", "_", raw or "item").strip("_")
    return cleaned or "item"


def save_stage1_crops(
    archive_image: Image.Image,
    vlm_image: Image.Image,
    page_layout: PageLayoutResult,
    staging_dir: Path,
    padding_ratio: float = 0.01,
) -> Dict[str, Any]:
    """기사 세그먼트(다중 타일 분할 포함), 독립 요소, 시각 캡션 문맥 크롭을 저장하고 매니페스트를 반환합니다."""
    staging_dir = Path(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = staging_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    if archive_image is not None and vlm_image is not None:
        arch_px = archive_image.width * archive_image.height
        vlm_px = vlm_image.width * vlm_image.height
        chosen_src = archive_image if arch_px >= vlm_px else vlm_image
    elif vlm_image is not None:
        chosen_src = vlm_image
    elif archive_image is not None:
        chosen_src = archive_image
    else:
        raise ValueError("save_stage1_crops requires at least one of archive_image or vlm_image")

    src_img = chosen_src.convert("RGB")
    try:
        w, h = src_img.size

        # stage1b_layout.json 저장
        layout_path = staging_dir / "stage1b_layout.json"
        layout_path.write_text(page_layout.model_dump_json(indent=2), encoding="utf-8")

        def _save_jpeg_and_close(im: Image.Image, out_path: Path, quality: int) -> Tuple[int, int]:
            rgb = im if im.mode == "RGB" else im.convert("RGB")
            try:
                rgb.save(out_path, format="JPEG", quality=quality)
                return rgb.width, rgb.height
            finally:
                if rgb is not im:
                    rgb.close()

        # 1. 기사 세그먼트 크롭
        article_crops: List[Dict[str, Any]] = []
        for art in page_layout.articles:
            safe_aid = _safe_id(art.id)
            ordered_segs = sorted(art.layout_segments, key=lambda s: s.seq)
            tiles_meta: List[Dict[str, Any]] = []
            rel_paths: List[str] = []
            abs_paths: List[str] = []
            global_tile_idx = 0

            for seg in ordered_segs:
                if seg.box is None:
                    continue
                l, t, r, b = denormalize_box(seg.box, w, h, padding_ratio=padding_ratio)
                if (r - l) < 8 or (b - t) < 8:
                    continue
                seg_crop = src_img.crop((l, t, r, b))
                subtiles: List[Image.Image] = []
                try:
                    subtiles = _subtile_crop_by_direction(seg_crop, text_direction=art.text_direction)
                    for t_idx, tile in enumerate(subtiles, start=1):
                        global_tile_idx += 1
                        fname = f"{safe_aid}_seg{seg.seq:02d}_tile{t_idx:02d}.jpg"
                        out_path = crops_dir / fname
                        tw, th = _save_jpeg_and_close(tile, out_path, quality=93)
                        rel_p = f"crops/{fname}"
                        rel_paths.append(rel_p)
                        abs_paths.append(str(out_path))
                        tiles_meta.append(
                            {
                                "seq": seg.seq,
                                "segment_seq": seg.seq,
                                "tile_index": global_tile_idx,
                                "seg_tile_index": t_idx,
                                "rel_path": rel_p,
                                "path": str(out_path),
                                "width": tw,
                                "height": th,
                                "box": seg.box.to_list(),
                            }
                        )
                finally:
                    for tile in subtiles:
                        if tile is not seg_crop:
                            tile.close()
                    seg_crop.close()

            article_crops.append(
                {
                    "article_id": art.id,
                    "headline": art.headline,
                    "text_direction": art.text_direction,
                    "segment_count": len(ordered_segs),
                    "crop_paths": rel_paths,
                    "abs_crop_paths": abs_paths,
                    "tiles": tiles_meta,
                }
            )

        # 2. 독립 요소(광고/제호/공고 등) 크롭
        standalone_crops: List[Dict[str, Any]] = []
        for sc in page_layout.standalone_contents:
            if sc.box is None:
                continue
            safe_sid = _safe_id(sc.id)
            l, t, r, b = denormalize_box(sc.box, w, h, padding_ratio=padding_ratio)
            if (r - l) < 8 or (b - t) < 8:
                continue
            sc_crop = src_img.crop((l, t, r, b))
            all_subtiles: List[Image.Image] = []
            try:
                is_tall = (b - t) > (r - l) * 2.2
                all_subtiles = _subtile_crop_by_direction(
                    sc_crop, text_direction="vertical" if is_tall else "horizontal"
                )
                subtiles = all_subtiles[:6]
                tiles_meta = []
                rel_paths = []
                abs_paths = []
                for t_idx, tile in enumerate(subtiles, start=1):
                    fname = f"std_{safe_sid}_tile{t_idx:02d}.jpg"
                    out_path = crops_dir / fname
                    tw, th = _save_jpeg_and_close(tile, out_path, quality=92)
                    rel_p = f"crops/{fname}"
                    rel_paths.append(rel_p)
                    abs_paths.append(str(out_path))
                    tiles_meta.append(
                        {
                            "tile_index": t_idx,
                            "rel_path": rel_p,
                            "path": str(out_path),
                            "width": tw,
                            "height": th,
                            "box": sc.box.to_list(),
                        }
                    )
            finally:
                for tile in all_subtiles:
                    if tile is not sc_crop:
                        tile.close()
                sc_crop.close()

            standalone_crops.append(
                {
                    "standalone_id": sc.id,
                    "content_type": sc.content_type,
                    "title": sc.title,
                    "crop_paths": rel_paths,
                    "abs_crop_paths": abs_paths,
                    "tiles": tiles_meta,
                }
            )

        # 3. 시각 자산 캡션 문맥 크롭
        stage1a_caption_boxes: List[Box] = []
        s1a_path = staging_dir / "stage1a.json"
        if s1a_path.is_file():
            try:
                s1a_obj = V2Stage1AResult.model_validate_json(s1a_path.read_text(encoding="utf-8"))
                stage1a_caption_boxes = [
                    blk.box
                    for blk in s1a_obj.blocks
                    if _map_label_to_som_category(blk.label) == "caption"
                ]
            except Exception:
                stage1a_caption_boxes = []

        caption_crops: List[Dict[str, Any]] = []
        for va in page_layout.visual_assets:
            if va.box is None:
                continue
            matched_cap_boxes = list(getattr(va, "_caption_boxes", None) or [])
            if not matched_cap_boxes and stage1a_caption_boxes:
                matched_cap_boxes = [
                    cb for cb in stage1a_caption_boxes if _box_edge_distance(cb, va.box) <= 85.0
                ]
            cap_img = _crop_caption_context(src_img, va.box, caption_boxes=matched_cap_boxes or None)
            if cap_img is None:
                continue
            try:
                safe_vid = _safe_id(va.id)
                fname = f"cap_{safe_vid}.jpg"
                out_path = crops_dir / fname
                cw, ch = _save_jpeg_and_close(cap_img, out_path, quality=92)
                rel_p = f"crops/{fname}"
                caption_crops.append(
                    {
                        "asset_id": va.id,
                        "asset_type": va.asset_type,
                        "draft_caption": va.caption,
                        "tile_index": 0,
                        "crop_path": rel_p,
                        "abs_crop_path": str(out_path),
                        "crop_paths": [rel_p],
                        "width": cw,
                        "height": ch,
                        "box": va.box.to_list(),
                    }
                )
            finally:
                cap_img.close()
    finally:
        src_img.close()

    manifest: Dict[str, Any] = {
        "staging_dir": str(staging_dir),
        "crops_dir": str(crops_dir),
        "image_size": [w, h],
        "archive_image_size": list(archive_image.size) if archive_image is not None else [w, h],
        "stage1b_layout_path": "stage1b_layout.json",
        "article_crops": article_crops,
        "standalone_crops": standalone_crops,
        "caption_crops": caption_crops,
    }

    manifest_path = staging_dir / "crops_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


__all__ = [
    "SoMCategory",
    "SoMMark",
    "V2Stage1BArticleGroup",
    "V2Stage1BStandaloneGroup",
    "V2VisualLink",
    "V2Stage1BGroupingSchema",
    "render_som_overlay",
    "group_articles_and_reading_order",
    "save_stage1_crops",
]
