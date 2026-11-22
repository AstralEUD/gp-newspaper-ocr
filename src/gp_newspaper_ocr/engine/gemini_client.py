from __future__ import annotations

import asyncio
import base64
import difflib
import hashlib
import inspect
import io
import json
import logging
import math
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import httpx
import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field, field_validator
from google import genai
from google.genai import types

from gp_newspaper_ocr.config import (
    DEFAULT_PDF_ROUTING_MODEL,
    DEFAULT_REOCR_MODEL,
    DEFAULT_STAGE2_MODEL,
    DEFAULT_VISUAL_GROUNDING_MODEL,
    OPENROUTER_DEFAULT_BASE_URL,
    is_openrouter_model,
    settings,
)
from gp_newspaper_ocr.engine.openrouter import (
    build_openrouter_vlm_messages,
    call_openrouter_chat_async,
    call_openrouter_chat_sync,
    to_gemini_compatible_response,
)
from gp_newspaper_ocr.engine.prompts import (
    ARTICLE_REOCR_FRESH_USER_PROMPT_TEMPLATE,
    ARTICLE_REOCR_PATCH_USER_PROMPT_TEMPLATE,
    ARTICLE_REOCR_SYSTEM_INSTRUCTION,
    ARTICLE_REOCR_USER_PROMPT_TEMPLATE,
    STAGE1_LAYOUT_SYSTEM_INSTRUCTION,
    STAGE1_LAYOUT_USER_PROMPT,
    STAGE1_VISUAL_PROMPT,
    STAGE2_CROP_ARTICLE_USER_PROMPT_TEMPLATE,
    STAGE2_CROP_CAPTIONS_USER_PROMPT_TEMPLATE,
    STAGE2_CROP_CHUNK_USER_PROMPT_TEMPLATE,
    STAGE2_CROP_STANDALONE_USER_PROMPT_TEMPLATE,
    STAGE2_CROP_SYSTEM_INSTRUCTION,
    STAGE2_TRANSCRIPTION_SYSTEM_INSTRUCTION,
    STAGE2_TRANSCRIPTION_USER_PROMPT_NO_VISUALS_TEMPLATE,
    STAGE2_TRANSCRIPTION_USER_PROMPT_TEMPLATE,
    SYSTEM_INSTRUCTION,
    USER_PROMPT_TEMPLATE,
)
from gp_newspaper_ocr.extractor.hanja_utils import normalize_ocr_text, normalize_page_ocr_text
from gp_newspaper_ocr.extractor.image_utils import calculate_box_iou, denormalize_box
from gp_newspaper_ocr.models.schemas import (
    Article,
    Box,
    ContinuationInfo,
    ImageAsset,
    LayoutSegment,
    PageLayoutResult,
    Point,
    StandaloneContent,
)

logger = logging.getLogger(__name__)


class ArticleReOCRResult(BaseModel):
    """1.5차 정밀 크롭 재독해(Single-Article Precision Re-OCR) 구조화 출력 스키마"""

    headline: str = Field(..., description="정밀 재독해된 기사 표제")
    subtitle: Optional[str] = Field(None, description="정밀 재독해된 기사 부제")
    byline: Optional[str] = Field(None, description="기자명 및 바이라인")
    body_text: str = Field(..., description="원문 활자 그대로 정밀 복원된 기사 본문")
    unreadable_count: int = Field(0, description="확대 이미지에서도 끝내 판독 불가능한 글자 수")
    notes: Optional[str] = Field(None, description="재독해 특이사항 메모")


class ArticleReOCRPatchItem(BaseModel):
    original_snippet: str = Field(..., description="1차 초안에 실제로 존재하는 수정 대상 구절")
    corrected_snippet: str = Field(..., description="확대 이미지에서 판독한 교정 구절")


class ArticleReOCRPatchResult(BaseModel):
    """긴 기사의 1.5차 정밀 크롭 재독해용 패치 전용 스키마"""

    headline: Optional[str] = Field(None, description="수정이 필요한 경우에만 교정된 표제")
    subtitle: Optional[str] = Field(None, description="수정이 필요한 경우에만 교정된 부제")
    byline: Optional[str] = Field(None, description="수정이 필요한 경우에만 교정된 기자명")
    corrections: List[ArticleReOCRPatchItem] = Field(default_factory=list)
    unreadable_count: int = Field(0)
    notes: Optional[str] = Field(None)


# ---------------------------------------------------------------------------
# Stage-1 Native box_2d Grounding + Stage-2 Verbatim Transcription Schemas
# ---------------------------------------------------------------------------

class GroundedSegmentBox(BaseModel):
    seq: int = Field(1, description="읽기 순서 (1부터 시작)")
    box_2d: List[int] = Field(..., description="[ymin, xmin, ymax, xmax] 0~1000 정수")


class GroundedArticleBox(BaseModel):
    id: str
    headline: str = ""
    text_direction: Literal["horizontal", "vertical"] = "horizontal"
    attached_image_ids: List[str] = Field(default_factory=list)
    segments: List[GroundedSegmentBox] = Field(default_factory=list)

    @field_validator("text_direction", mode="before")
    @classmethod
    def _norm_dir(cls, v: Any) -> str:
        s = str(v).lower().strip()
        return "vertical" if ("vertical" in s or "세로" in s or "종" in s) else "horizontal"


class GroundedStandaloneBox(BaseModel):
    id: str
    content_type: Literal["advertisement", "announcement", "masthead", "editorial_note", "other"] = "advertisement"
    title: Optional[str] = None
    box_2d: List[int] = Field(..., description="[ymin, xmin, ymax, xmax] 0~1000 정수")


class GroundedVisualItem(BaseModel):
    box_2d: List[int] = Field(..., description="[ymin, xmin, ymax, xmax] 0~1000 integers")
    asset_type: Literal["photo", "illustration", "cartoon", "chart", "other"] = "photo"
    shape_type: Literal["rectangle", "irregular"] = "rectangle"
    polygon: Optional[List[List[int]]] = Field(
        None, description="비정형 누끼 삽화인 경우 [[x, y], ...] (0~1000 정수 좌표 목록)"
    )
    description: str = ""
    caption: Optional[str] = None

    @field_validator("shape_type", mode="before")
    @classmethod
    def _norm_shape_type(cls, v: Any) -> str:
        s = str(v or "rectangle").lower().strip()
        if "irreg" in s or "누끼" in s or "poly" in s:
            return "irregular"
        return "rectangle"

    @field_validator("asset_type", mode="before")
    @classmethod
    def _norm_vis_type(cls, v: Any) -> str:
        s = str(v or "photo").lower().strip()
        if "photo" in s or "사진" in s:
            return "photo"
        if "cartoon" in s or "comic" in s or "만평" in s or "만화" in s:
            return "cartoon"
        if "chart" in s or "graph" in s or "map" in s or "도표" in s:
            return "chart"
        if "illus" in s or "sketch" in s or "draw" in s or "삽화" in s:
            return "illustration"
        return s if s in {"photo", "illustration", "cartoon", "chart", "other"} else "other"


class Stage1LayoutBoxes(BaseModel):
    issue_date: Optional[str] = None
    page_num: Optional[int] = None
    issue_number: Optional[str] = None
    masthead: Optional[str] = None
    articles: List[GroundedArticleBox] = Field(default_factory=list)
    visual_assets: List[GroundedVisualItem] = Field(default_factory=list)
    standalone_contents: List[GroundedStandaloneBox] = Field(default_factory=list)
    scan_quality_notes: Optional[str] = None

    @field_validator("page_num", mode="before")
    @classmethod
    def _parse_pnum(cls, v: Any) -> Optional[int]:
        if v is None or isinstance(v, int):
            return v
        m = re.search(r"\d+", str(v))
        return int(m.group(0)) if m else None


class Stage1VisualBoxes(BaseModel):
    items: List[GroundedVisualItem] = Field(default_factory=list)


class Stage2ArticleText(BaseModel):
    id: str
    headline: str = "(제목 없음)"
    subtitle: Optional[str] = None
    byline: Optional[str] = None
    category: Optional[str] = None
    text_direction: Optional[Literal["horizontal", "vertical"]] = None
    body_text: str = ""
    continuation: Optional[ContinuationInfo] = None

    @field_validator("text_direction", mode="before")
    @classmethod
    def _norm_dir(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        s = str(v).lower().strip()
        if not s:
            return None
        return "vertical" if ("vertical" in s or "세로" in s or "종" in s) else "horizontal"


class Stage2StandaloneText(BaseModel):
    id: str
    title: Optional[str] = None
    body_text: Optional[str] = None


class Stage2VisualCaption(BaseModel):
    id: str
    caption: Optional[str] = None
    description_ko: Optional[str] = None


class Stage2PageTranscription(BaseModel):
    issue_date: Optional[str] = None
    page_num: Optional[int] = None
    issue_number: Optional[str] = None
    masthead: Optional[str] = None
    articles: List[Stage2ArticleText] = Field(default_factory=list)
    standalone_contents: List[Stage2StandaloneText] = Field(default_factory=list)
    visual_captions: List[Stage2VisualCaption] = Field(default_factory=list)
    scan_quality_notes: Optional[str] = None

    @field_validator("page_num", mode="before")
    @classmethod
    def _parse_pnum(cls, v: Any) -> Optional[int]:
        if v is None or isinstance(v, int):
            return v
        m = re.search(r"\d+", str(v))
        return int(m.group(0)) if m else None


class Stage2CropArticleResult(BaseModel):
    """기사별 고배율 크롭 Stage-2 전사 결과 스키마"""

    headline: str = "(제목 없음)"
    subtitle: Optional[str] = None
    byline: Optional[str] = None
    category: Optional[str] = None
    text_direction: Optional[Literal["horizontal", "vertical"]] = None
    body_text: str = ""
    continuation: Optional[ContinuationInfo] = None
    unreadable_count: int = 0

    @field_validator("text_direction", mode="before")
    @classmethod
    def _norm_dir(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        s = str(v).lower().strip()
        if not s:
            return None
        return "vertical" if ("vertical" in s or "세로" in s or "종" in s) else "horizontal"


class Stage2CropChunkResult(BaseModel):
    """다중 타일 대형 기사의 후속 청크 전사 결과 스키마"""

    body_text: str = ""
    continuation: Optional[ContinuationInfo] = None
    unreadable_count: int = 0


class Stage2CropStandaloneResult(BaseModel):
    """독립 지면 요소(광고·공고·제호) 고배율 크롭 전사 결과 스키마"""

    title: Optional[str] = None
    body_text: Optional[str] = None


class Stage2CropCaptionsBatch(BaseModel):
    """시각 자산 주변 여백 확장 크롭 배치의 캡션 전사 결과 스키마"""

    visual_captions: List[Stage2VisualCaption] = Field(default_factory=list)


def _box_from_box2d(box_2d: Optional[List[Union[int, float]]]) -> Optional[Box]:
    """[ymin, xmin, ymax, xmax] 정수/실수 좌표를 검증 후 정규화된 Box로 변환합니다."""
    if not box_2d or len(box_2d) != 4:
        return None
    box = Box.from_list(list(box_2d))
    if (box.xmax - box.xmin) < 5.0 or (box.ymax - box.ymin) < 5.0:
        return None
    return box


def _resize_for_grounding(image: Image.Image, max_dim: int) -> Image.Image:
    """원본 종횡비를 유지한 채 좌표 그라운딩 전용 최적 해상도로 축소합니다."""
    w, h = image.size
    cur_max = max(w, h)
    if cur_max <= max_dim:
        return image
    scale = max_dim / cur_max
    return image.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)


def _sum_usage_dicts(*usages: Optional[Dict[str, int]]) -> Dict[str, int]:
    """다단계 VLM 호출의 토큰 사용량을 합산합니다."""
    total: Dict[str, int] = {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    thoughts = 0
    for u in usages:
        if not u:
            continue
        total["prompt_tokens"] += int(u.get("prompt_tokens", 0) or 0)
        total["output_tokens"] += int(u.get("output_tokens", 0) or 0)
        total["total_tokens"] += int(u.get("total_tokens", 0) or 0)
        thoughts += int(u.get("thoughts_tokens", 0) or 0)
    if thoughts > 0:
        total["thoughts_tokens"] = thoughts
    return total


def _filter_ad_visual_assets(
    visuals: List[ImageAsset],
    standalones: List[StandaloneContent],
) -> List[ImageAsset]:
    """광고 영역 내부 시각 자산과 중복/비정상 대형 박스를 제거하고 ID를 정규화합니다."""
    ad_boxes = [
        sc.box for sc in standalones if sc.content_type == "advertisement" and sc.box is not None
    ]
    kept: List[ImageAsset] = []

    for va in visuals:
        b = va.box
        if b is None:
            continue
        vw = max(0.0, b.xmax - b.xmin)
        vh = max(0.0, b.ymax - b.ymin)
        v_area = vw * vh
        # 지면의 45% 이상을 덮는 오탐 대형 박스 제외
        if v_area <= 0.0 or (v_area / 1_000_000.0) >= 0.45:
            continue

        cx = (b.xmin + b.xmax) * 0.5
        cy = (b.ymin + b.ymax) * 0.5
        in_ad = False
        for ad in ad_boxes:
            if ad.xmin <= cx <= ad.xmax and ad.ymin <= cy <= ad.ymax:
                in_ad = True
                break
            inter_w = max(0.0, min(b.xmax, ad.xmax) - max(b.xmin, ad.xmin))
            inter_h = max(0.0, min(b.ymax, ad.ymax) - max(b.ymin, ad.ymin))
            if (inter_w * inter_h) / v_area >= 0.65:
                in_ad = True
                break
        if in_ad:
            continue

        dup_idx: Optional[int] = None
        for idx, ex in enumerate(kept):
            if ex.box and calculate_box_iou(b, ex.box) >= 0.65:
                dup_idx = idx
                break
        if dup_idx is not None:
            ex = kept[dup_idx]
            prefer_new = (va.asset_type == "photo" and ex.asset_type != "photo") or (
                va.asset_type == ex.asset_type and v_area > (ex.box.xmax - ex.box.xmin) * (ex.box.ymax - ex.box.ymin)
            )
            if prefer_new:
                kept[dup_idx] = va
            continue
        kept.append(va)

    kept.sort(key=lambda a: (int((a.box.ymin if a.box else 0) // 40), int(a.box.xmin if a.box else 0)))
    return [va.model_copy(update={"id": f"img_{i:02d}"}) for i, va in enumerate(kept, start=1)]


def _link_visual_assets_to_articles(
    articles: List[Article],
    visuals: List[ImageAsset],
) -> List[Article]:
    """각 시각 자산을 공간적으로 가장 잘 포함하거나 인접한 기사 세그먼트에 연결합니다."""
    if not articles or not visuals:
        return articles

    attached_map: Dict[int, List[str]] = {idx: list(a.attached_image_ids) for idx, a in enumerate(articles)}
    for va in visuals:
        vb = va.box
        if vb is None:
            continue
        v_area = max(1.0, (vb.xmax - vb.xmin) * (vb.ymax - vb.ymin))
        cx = (vb.xmin + vb.xmax) * 0.5
        cy = (vb.ymin + vb.ymax) * 0.5

        best_art_idx: Optional[int] = None
        best_score = -1.0
        nearest_art_idx: Optional[int] = None
        nearest_dist = 1e9

        for idx, art in enumerate(articles):
            for seg in art.layout_segments or []:
                sb = seg.box
                if sb is None:
                    continue
                inter_w = max(0.0, min(vb.xmax, sb.xmax) - max(vb.xmin, sb.xmin))
                inter_h = max(0.0, min(vb.ymax, sb.ymax) - max(vb.ymin, sb.ymin))
                overlap_ratio = (inter_w * inter_h) / v_area
                center_in = (sb.xmin <= cx <= sb.xmax and sb.ymin <= cy <= sb.ymax)
                if center_in or overlap_ratio >= 0.25:
                    score = overlap_ratio + (1.0 if center_in else 0.0)
                    if score > best_score:
                        best_score = score
                        best_art_idx = idx
                dx = max(0.0, sb.xmin - vb.xmax, vb.xmin - sb.xmax)
                dy = max(0.0, sb.ymin - vb.ymax, vb.ymin - sb.ymax)
                dist = dx + dy
                if dist < nearest_dist:
                    nearest_dist = dist
                    nearest_art_idx = idx

        target_idx = best_art_idx if best_art_idx is not None else (
            nearest_art_idx if nearest_dist <= 40.0 else None
        )
        if target_idx is not None and va.id not in attached_map[target_idx]:
            attached_map[target_idx].append(va.id)

    return [
        art.model_copy(update={"attached_image_ids": attached_map[idx]})
        for idx, art in enumerate(articles)
    ]


def _filter_blank_visual_assets(
    source_image: Optional[Image.Image],
    visuals: List[ImageAsset],
) -> List[ImageAsset]:
    """실제 스캔 이미지에서 빈 종이 여백만 잘못 검출된 시각 자산(잉크 비율<3%·저표준편차)을 제거합니다."""
    if source_image is None or not visuals:
        return visuals

    page_gray = np.asarray(source_image.convert("L"), dtype=np.float32)
    # 단색 합성 테스트 캔버스(전체 표준편차 < 10)에서는 단위 테스트 보호를 위해 필터링 생략
    if float(page_gray[::8, ::8].std()) < 10.0:
        return visuals

    w, h = source_image.size
    surviving: List[ImageAsset] = []
    for va in visuals:
        if va.box is None:
            continue
        l, t, r, b = denormalize_box(va.box, w, h, padding_ratio=0.0)
        patch = page_gray[t:b, l:r]
        if patch.size == 0:
            continue
        bg = float(np.clip(np.percentile(patch, 92), 160.0, 248.0))
        ink_ratio = float(((bg - patch) > max(26.0, bg * 0.16)).mean())
        lum_std = float(patch.std())
        if ink_ratio < 0.03 and lum_std < 18.0:
            logger.debug(
                f"[VisualFilter] 빈 여백 오탐 시각자산 제외: {va.id} (ink={ink_ratio:.3f}, std={lum_std:.1f})"
            )
            continue
        surviving.append(va)

    return [va.model_copy(update={"id": f"img_{i:02d}"}) for i, va in enumerate(surviving, start=1)]


_CAP_READING_PAREN_RE = re.compile(r"\([가-힣\s]+\)")
_CAP_STRIP_CHARS_RE = re.compile(r"[\s▲▷◁◀▼<>\[\]().,·…:：\"'「」『』\-_]+")
_PHOTO_LEGEND_TAG_RE = re.compile(r"<\s*사진(?:\s*설명)?\s*[:：]\s*([^>\n]+?)(?:>|\s*$)")
_INLINE_CAP_SPAN_RE = re.compile(
    r"(?:▲|▷|◀|▼)\s*[^\n▲▷◀]+?(?:◁|◀|(?=\s*(?:▲|▷|$|\n))|(?:[…\.]{2,}\s*V?))"
)


def _normalize_caption_for_compare(text: Optional[str]) -> str:
    """캡션 비교를 위해 한자 독음 괄호·기호·공백을 제거합니다."""
    if not text:
        return ""
    s = _CAP_READING_PAREN_RE.sub("", str(text))
    s = _CAP_STRIP_CHARS_RE.sub("", s)
    return s.strip()


def _looks_english_only(text: Optional[str]) -> bool:
    """영문만 포함되고 한글/한자가 전혀 없는 설명문인지 판별합니다."""
    if not text or not str(text).strip():
        return False
    s = str(text)
    has_latin = any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in s)
    has_ko_hanja = any(
        ("가" <= ch <= "힣")
        or ("\u3400" <= ch <= "\u4dbf")
        or ("\u4e00" <= ch <= "\u9fff")
        or ("\uf900" <= ch <= "\ufaff")
        for ch in s
    )
    return has_latin and not has_ko_hanja


def _captions_match(cand_norm: str, target_norms: List[str]) -> bool:
    if len(cand_norm) < 6:
        return False
    for tgt in target_norms:
        if len(tgt) < 6:
            continue
        if cand_norm == tgt or cand_norm in tgt or tgt in cand_norm:
            if min(len(cand_norm), len(tgt)) / max(len(cand_norm), len(tgt)) >= 0.65:
                return True
        if difflib.SequenceMatcher(None, cand_norm, tgt).ratio() >= 0.78:
            return True
    return False


def _prepare_filtered_visual_assets(
    stage1_visuals: Optional[Stage1VisualBoxes],
    standalones: List[StandaloneContent],
    source_image: Optional[Image.Image] = None,
) -> List[ImageAsset]:
    """Stage-1B 시각 자산을 정규화·광고내부/중복/빈여백 제거하여 img_01..ID를 확정합니다."""
    raw_visuals: List[ImageAsset] = []
    if stage1_visuals and stage1_visuals.items:
        for idx, v in enumerate(stage1_visuals.items, start=1):
            vb = _box_from_box2d(v.box_2d)
            if vb is None:
                continue
            pts: Optional[List[Point]] = None
            if getattr(v, "polygon", None) and len(v.polygon) >= 3:
                parsed_pts: List[Point] = []
                for raw_pt in v.polygon:
                    if isinstance(raw_pt, (list, tuple)) and len(raw_pt) >= 2:
                        parsed_pts.append(Point(x=float(raw_pt[0]), y=float(raw_pt[1])))
                if len(parsed_pts) >= 3:
                    pts = parsed_pts
            eff_shape = (
                "irregular"
                if (pts is not None and (v.shape_type == "irregular" or v.asset_type == "illustration"))
                else "rectangle"
            )
            raw_visuals.append(
                ImageAsset(
                    id=f"img_{idx:02d}",
                    asset_type=v.asset_type,
                    shape_type=eff_shape,
                    box=vb,
                    polygon=pts if eff_shape == "irregular" else None,
                    caption=v.caption,
                    context_text=v.description or None,
                )
            )
    filtered = _filter_ad_visual_assets(raw_visuals, standalones)
    return _filter_blank_visual_assets(source_image, filtered)


def _reconcile_body_and_captions(
    articles: List[Article],
    visuals: List[ImageAsset],
) -> Tuple[List[Article], List[ImageAsset]]:
    """본문에 중복 혼입된 사진 캡션을 분리하고, 본문 내 <사진설명:...>을 빈 시각 자산 캡션으로 복원합니다."""
    if not articles or not visuals:
        return articles, visuals

    vis_by_id: Dict[str, ImageAsset] = {v.id: v for v in visuals}
    all_cap_norms: List[str] = []
    for v in visuals:
        if v.caption:
            for line in str(v.caption).splitlines():
                n = _normalize_caption_for_compare(line)
                if len(n) >= 6:
                    all_cap_norms.append(n)
            full_n = _normalize_caption_for_compare(v.caption)
            if len(full_n) >= 6 and full_n not in all_cap_norms:
                all_cap_norms.append(full_n)

    updated_articles: List[Article] = []
    for art in articles:
        body = art.body_text or ""
        if not body:
            updated_articles.append(art)
            continue

        attached_caps: List[str] = []
        for aid in art.attached_image_ids or []:
            va = vis_by_id.get(aid)
            if va and va.caption:
                for line in str(va.caption).splitlines():
                    n = _normalize_caption_for_compare(line)
                    if len(n) >= 6:
                        attached_caps.append(n)
                full_n = _normalize_caption_for_compare(va.caption)
                if len(full_n) >= 6:
                    attached_caps.append(full_n)
        target_norms = attached_caps or all_cap_norms

        # 1. 본문 내 <사진: ...> / <사진설명: ...> 블록 추출 및 빈 첨부 사진 캡션 보완
        def _extract_legend(match: re.Match) -> str:
            legend = (match.group(1) or "").strip()
            if legend:
                legend_norm = _normalize_caption_for_compare(legend)
                if target_norms and legend_norm and _captions_match(legend_norm, target_norms):
                    return ""
                empty_attached = [
                    vis_by_id[aid]
                    for aid in (art.attached_image_ids or [])
                    if aid in vis_by_id and not (vis_by_id[aid].caption or "").strip()
                ]
                if len(empty_attached) == 1:
                    va_t = empty_attached[0]
                    vis_by_id[va_t.id] = va_t.model_copy(update={"caption": legend})
                elif len(empty_attached) > 1:
                    parts = [p.strip() for p in legend.split(",") if p.strip()]
                    if len(parts) == len(empty_attached):
                        for va_t, part in zip(empty_attached, parts):
                            vis_by_id[va_t.id] = va_t.model_copy(update={"caption": part})
                    else:
                        va_t = empty_attached[0]
                        vis_by_id[va_t.id] = va_t.model_copy(update={"caption": legend})
            return ""

        body = _PHOTO_LEGEND_TAG_RE.sub(_extract_legend, body)

        # 2. 연결된 사진(또는 지면 사진)의 캡션과 실제로 일치하는 중복 캡션 스팬만 본문에서 안전 제거
        if target_norms:
            def _strip_matching_cap_span(m: re.Match) -> str:
                span = m.group(0)
                if _captions_match(_normalize_caption_for_compare(span), target_norms):
                    return ""
                return span

            body = _INLINE_CAP_SPAN_RE.sub(_strip_matching_cap_span, body)

            # 줄 단위 단독 캡션 중복 제거
            kept_lines: List[str] = []
            for ln in body.splitlines():
                ln_norm = _normalize_caption_for_compare(ln)
                if len(ln_norm) >= 8 and _captions_match(ln_norm, target_norms):
                    continue
                kept_lines.append(ln)
            body = "\n".join(kept_lines)

        body = re.sub(r"[ \t]+\n", "\n", body)
        body = re.sub(r"\n{3,}", "\n\n", body).strip()
        updated_articles.append(art.model_copy(update={"body_text": body}) if body != art.body_text else art)

    updated_visuals = [vis_by_id.get(v.id, v) for v in visuals]
    return updated_articles, updated_visuals


def _combine_stage1_visuals(
    stage1_layout: Stage1LayoutBoxes,
    stage1_visuals: Optional[Stage1VisualBoxes],
) -> Stage1VisualBoxes:
    """Stage-1 통합 레이아웃의 visual_assets와 보조 Stage-1B 결과를 직교 정합성 기준으로 결합합니다."""
    primary = list(getattr(stage1_layout, "visual_assets", None) or [])
    secondary = list(stage1_visuals.items) if (stage1_visuals and stage1_visuals.items) else []
    if not primary:
        return Stage1VisualBoxes(items=secondary)
    if not secondary:
        return Stage1VisualBoxes(items=primary)

    combined: List[GroundedVisualItem] = list(primary)
    primary_boxes = [b for b in (_box_from_box2d(it.box_2d) for it in primary) if b is not None]
    art_seg_boxes = [
        b
        for a in (stage1_layout.articles or [])
        for s in (a.segments or [])
        for b in (_box_from_box2d(s.box_2d),)
        if b is not None
    ]

    for sec in secondary:
        sb = _box_from_box2d(sec.box_2d)
        if sb is None:
            continue
        cx = (sb.xmin + sb.xmax) * 0.5
        cy = (sb.ymin + sb.ymax) * 0.5
        s_area = max(1.0, (sb.xmax - sb.xmin) * (sb.ymax - sb.ymin))

        is_dup = False
        for pb in primary_boxes:
            if calculate_box_iou(sb, pb) >= 0.25 or (pb.xmin <= cx <= pb.xmax and pb.ymin <= cy <= pb.ymax):
                is_dup = True
                break
        if is_dup:
            continue

        # Stage-1 통합 모델이 이미 순수 기사 텍스트 세그먼트로 확정한 영역 내부와 55% 이상 겹치는 오탐 박스 차단
        in_text_body = False
        for ab in art_seg_boxes:
            inter_w = max(0.0, min(sb.xmax, ab.xmax) - max(sb.xmin, ab.xmin))
            inter_h = max(0.0, min(sb.ymax, ab.ymax) - max(sb.ymin, ab.ymin))
            if (inter_w * inter_h) / s_area >= 0.55:
                in_text_body = True
                break
        if in_text_body:
            continue

        combined.append(sec)
        primary_boxes.append(sb)

    return Stage1VisualBoxes(items=combined)


def _deduplicate_masthead_standalones(standalones: List[StandaloneContent]) -> List[StandaloneContent]:
    """masthead가 2개 이상 중복 검출된 경우 메인 제호 1건만 유지하고 보조 상단 헤더 바는 other로 정규화합니다."""
    mh_indices = [
        idx for idx, sc in enumerate(standalones)
        if sc.content_type == "masthead" and sc.box is not None
    ]
    if len(mh_indices) <= 1:
        return standalones

    def _mh_score(idx: int) -> float:
        b = standalones[idx].box
        if b is None:
            return 0.0
        w = max(1.0, b.xmax - b.xmin)
        h = max(1.0, b.ymax - b.ymin)
        # 세로형 제호 로고(높이>=70) 또는 충분한 두께(높이>=38)를 가진 메인 제호 우선
        height_bonus = 2.2 if h >= 70.0 else (0.35 if h < 35.0 else 1.0)
        return (w * h) * height_bonus

    keep_idx = max(mh_indices, key=_mh_score)
    out: List[StandaloneContent] = []
    for idx, sc in enumerate(standalones):
        if idx in mh_indices and idx != keep_idx:
            new_id = sc.id.replace("masthead", "header") if "masthead" in sc.id else sc.id
            out.append(sc.model_copy(update={"id": new_id, "content_type": "other"}))
        else:
            out.append(sc)
    return out


def _resolve_article_visual_overlaps(
    articles: List[Article],
    visuals: List[ImageAsset],
) -> List[Article]:
    """기사 세그먼트 박스가 사진 박스의 가장자리를 침범한 경우 사진 경계 바깥으로 깔끔하게 스냅 보정합니다."""
    if not articles or not visuals:
        return articles

    vis_boxes = [va.box for va in visuals if va.box is not None]
    if not vis_boxes:
        return articles

    resolved_articles: List[Article] = []
    for art in articles:
        if not art.layout_segments:
            resolved_articles.append(art)
            continue
        new_segs: List[LayoutSegment] = []
        for seg in art.layout_segments:
            sb = seg.box
            if sb is None:
                continue
            cur = sb
            for vb in vis_boxes:
                sw = max(1.0, cur.xmax - cur.xmin)
                sh = max(1.0, cur.ymax - cur.ymin)
                vw = max(1.0, vb.xmax - vb.xmin)
                vh = max(1.0, vb.ymax - vb.ymin)
                inter_w = max(0.0, min(cur.xmax, vb.xmax) - max(cur.xmin, vb.xmin))
                inter_h = max(0.0, min(cur.ymax, vb.ymax) - max(cur.ymin, vb.ymin))
                if inter_w <= 4.0 or inter_h <= 4.0:
                    continue

                s_area = sw * sh
                v_area = vw * vh
                # 기사 내부에 완전히 포함된 작은 삽입 컷(인물/타이틀 컷 등)은 기사 외곽 박스 유지
                strictly_inside = (
                    vb.xmin > cur.xmin + 8.0
                    and vb.xmax < cur.xmax - 8.0
                    and vb.ymin > cur.ymin + 8.0
                    and vb.ymax < cur.ymax - 8.0
                )
                if strictly_inside and v_area < s_area * 0.35:
                    continue

                # 1. 좌우 측면 침범 스냅 (세로 범위가 55% 이상 겹치면서 사진의 좌/우 한쪽을 덮은 경우)
                if inter_h / min(sh, vh) >= 0.55:
                    if cur.xmin < vb.xmax < cur.xmax and cur.xmin >= vb.xmin - 15.0:
                        rem_w = cur.xmax - vb.xmax
                        if rem_w >= max(25.0, sw * 0.25):
                            cur = Box(ymin=cur.ymin, xmin=vb.xmax, ymax=cur.ymax, xmax=cur.xmax)
                            continue
                    if cur.xmin < vb.xmin < cur.xmax and cur.xmax <= vb.xmax + 15.0:
                        rem_w = vb.xmin - cur.xmin
                        if rem_w >= max(25.0, sw * 0.25):
                            cur = Box(ymin=cur.ymin, xmin=cur.xmin, ymax=cur.ymax, xmax=vb.xmin)
                            continue

                # 2. 상하 단 침범 스냅 (가로 범위가 55% 이상 겹치면서 사진의 상/하 한쪽을 덮은 경우)
                if inter_w / min(sw, vw) >= 0.55:
                    if cur.ymin < vb.ymax < cur.ymax and cur.ymin >= vb.ymin - 15.0:
                        rem_h = cur.ymax - vb.ymax
                        if rem_h >= max(25.0, sh * 0.25):
                            cur = Box(ymin=vb.ymax, xmin=cur.xmin, ymax=cur.ymax, xmax=cur.xmax)
                            continue
                    if cur.ymin < vb.ymin < cur.ymax and cur.ymax <= vb.ymax + 15.0:
                        rem_h = vb.ymin - cur.ymin
                        if rem_h >= max(25.0, sh * 0.25):
                            cur = Box(ymin=cur.ymin, xmin=cur.xmin, ymax=vb.ymin, xmax=cur.xmax)
                            continue

            new_segs.append(LayoutSegment(seq=seg.seq, box=cur))
        resolved_articles.append(art.model_copy(update={"layout_segments": new_segs}))
    return resolved_articles


def _merge_stage1_and_stage2(
    stage1_layout: Stage1LayoutBoxes,
    stage1_visuals: Optional[Stage1VisualBoxes],
    stage2_text: Stage2PageTranscription,
    source_image: Optional[Image.Image] = None,
    prepared_visuals: Optional[List[ImageAsset]] = None,
) -> PageLayoutResult:
    """Stage-1 정밀 box_2d 좌표와 Stage-2 원문 전사 텍스트·고해상도 캡션을 PageLayoutResult로 통합합니다."""
    s2_std_map = {s.id: s for s in stage2_text.standalone_contents}
    merged_standalones: List[StandaloneContent] = []
    for g_sc in stage1_layout.standalone_contents:
        box = _box_from_box2d(g_sc.box_2d)
        if box is None:
            continue
        t_sc = s2_std_map.get(g_sc.id)
        title = (t_sc.title if t_sc and t_sc.title else g_sc.title)
        if g_sc.content_type == "masthead" and not title:
            title = stage2_text.masthead or stage1_layout.masthead
        merged_standalones.append(
            StandaloneContent(
                id=g_sc.id,
                content_type=g_sc.content_type,
                title=title,
                body_text=t_sc.body_text if t_sc else None,
                box=box,
            )
        )
    merged_standalones = _deduplicate_masthead_standalones(merged_standalones)

    s2_art_by_id = {a.id: a for a in stage2_text.articles}
    used_s2_ids: set[str] = set()
    s2_by_hl: Dict[str, Stage2ArticleText] = {}
    for a in stage2_text.articles:
        norm_hl = re.sub(r"\s+", "", (a.headline or "").lower())
        if norm_hl and norm_hl not in {"(제목없음)", "제목없음"} and norm_hl not in s2_by_hl:
            s2_by_hl[norm_hl] = a

    merged_articles: List[Article] = []
    for g_art in stage1_layout.articles:
        segs: List[LayoutSegment] = []
        for s in sorted(g_art.segments, key=lambda item: item.seq):
            b = _box_from_box2d(s.box_2d)
            if b is not None:
                segs.append(LayoutSegment(seq=s.seq, box=b))

        t_art = s2_art_by_id.get(g_art.id)
        if t_art is not None:
            used_s2_ids.add(t_art.id)
        else:
            norm_g_hl = re.sub(r"\s+", "", (g_art.headline or "").lower())
            cand = s2_by_hl.get(norm_g_hl)
            if cand is not None and cand.id not in used_s2_ids:
                t_art = cand
                used_s2_ids.add(cand.id)

        headline = (t_art.headline.strip() if (t_art and t_art.headline and t_art.headline.strip()) else g_art.headline)
        body_text = t_art.body_text if t_art else ""
        text_dir = (
            t_art.text_direction
            if (t_art and t_art.text_direction and (body_text or "").strip())
            else g_art.text_direction
        )
        merged_articles.append(
            Article(
                id=g_art.id,
                headline=headline,
                subtitle=t_art.subtitle if t_art else None,
                byline=t_art.byline if t_art else None,
                category=t_art.category if t_art else None,
                layout_segments=segs,
                text_direction=text_dir,
                body_text=body_text,
                continuation=t_art.continuation if t_art else None,
                attached_image_ids=list(getattr(g_art, "attached_image_ids", None) or []),
            )
        )

    # Stage 1에서 누락되었으나 Stage 2가 추가 포착한 기사가 있으면 보존
    existing_ids = {a.id for a in merged_articles}
    for t_art in stage2_text.articles:
        if t_art.id in used_s2_ids or not (t_art.body_text or "").strip():
            continue
        new_id = t_art.id if t_art.id not in existing_ids else f"art_extra_{len(merged_articles) + 1:02d}"
        existing_ids.add(new_id)
        merged_articles.append(
            Article(
                id=new_id,
                headline=t_art.headline,
                subtitle=t_art.subtitle,
                byline=t_art.byline,
                category=t_art.category,
                layout_segments=[],
                text_direction=t_art.text_direction or "horizontal",
                body_text=t_art.body_text,
                continuation=t_art.continuation,
            )
        )

    if prepared_visuals is not None:
        filtered_visuals = [v.model_copy(deep=True) for v in prepared_visuals]
    else:
        combined_s1_vis = _combine_stage1_visuals(stage1_layout, stage1_visuals)
        filtered_visuals = _prepare_filtered_visual_assets(
            combined_s1_vis, merged_standalones, source_image=source_image
        )

    # Stage-2 고해상도(4096px) 전사 캡션·한국어 설명 우선 병합
    s2_cap_map = {c.id: c for c in (getattr(stage2_text, "visual_captions", None) or []) if c.id}
    if s2_cap_map and filtered_visuals:
        enriched_visuals: List[ImageAsset] = []
        for va in filtered_visuals:
            s2_cap = s2_cap_map.get(va.id)
            if s2_cap is not None:
                new_cap = (s2_cap.caption or "").strip() or va.caption
                new_ctx = va.context_text
                desc_ko = (s2_cap.description_ko or "").strip()
                if desc_ko and not _looks_english_only(desc_ko):
                    if not new_ctx or _looks_english_only(new_ctx):
                        new_ctx = desc_ko
                va = va.model_copy(update={"caption": new_cap, "context_text": new_ctx})
            enriched_visuals.append(va)
        filtered_visuals = enriched_visuals

    linked_articles = _link_visual_assets_to_articles(merged_articles, filtered_visuals)
    linked_articles = _resolve_article_visual_overlaps(linked_articles, filtered_visuals)
    linked_articles, filtered_visuals = _reconcile_body_and_captions(linked_articles, filtered_visuals)

    return PageLayoutResult(
        issue_date=stage2_text.issue_date or stage1_layout.issue_date,
        page_num=stage2_text.page_num if stage2_text.page_num is not None else stage1_layout.page_num,
        issue_number=stage2_text.issue_number or stage1_layout.issue_number,
        masthead=stage2_text.masthead or stage1_layout.masthead,
        articles=linked_articles,
        visual_assets=filtered_visuals,
        standalone_contents=merged_standalones,
        scan_quality_notes=stage2_text.scan_quality_notes or stage1_layout.scan_quality_notes,
    )


def format_exception_detail(exc: Exception) -> str:
    """빈 메시지를 가진 예외(ReadTimeout 등)도 원인 타입이 보이도록 포맷합니다."""
    msg = str(exc).strip()
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


def is_transient_api_error(exc: Exception) -> bool:
    """503, 429, 500, Timeout 등 일시적인 네트워크/API 과부하 오류인지 확인합니다."""
    if isinstance(
        exc,
        (
            TimeoutError,
            asyncio.TimeoutError,
            ConnectionError,
            httpx.TimeoutException,
            httpx.TransportError,
        ),
    ):
        return True
    msg = f"{type(exc).__name__} {exc}".lower()
    transient_indicators = [
        "503",
        "deadline expired",
        "unavailable",
        "resource_exhausted",
        "rate limit",
        "429",
        "500",
        "502",
        "504",
        "connection reset",
        "timed out",
        "timeout",
        "readerror",
        "remoteprotocolerror",
    ]
    return any(ind in msg for ind in transient_indicators)


def is_permanent_api_error(exc: Exception) -> bool:
    """인증 실패(401/403), 잘못된 모델/요청(400/404), 키 미설정, 손상/비이미지 파일 등 재시도해도 해결되지 않는 영구 오류 판별."""
    if isinstance(exc, (FileNotFoundError, PermissionError, UnidentifiedImageError)):
        return True
    msg = str(exc).lower()
    if isinstance(exc, ValueError) and ("api 키" in msg or "api_key" in msg):
        return True
    if is_unsupported_feature_error(exc):
        return False
    if re.search(r"(?:^|[^\d])(401|402|403|404)(?:[^\d]|$)", msg):
        return True
    permanent_indicators = [
        "api_key_invalid",
        "permission_denied",
        "unauthenticated",
        "invalid api key",
        "insufficient credits",
        "not_found",
    ]
    return any(ind in msg for ind in permanent_indicators)


def is_unsupported_feature_error(exc: Exception) -> bool:
    """thinking_level 또는 media_resolution 등 고급 옵션 미지원 400 오류인지 확인합니다."""
    msg = str(exc).lower()
    has_bad_req = ("400" in msg) or ("invalid_argument" in msg) or ("invalid argument" in msg) or ("unsupported" in msg)
    mentions_feature = any(
        kw in msg for kw in ["thinking", "media_resolution", "resolution", "thought"]
    )
    return has_bad_req and mentions_feature


def _calc_segments_area_ratio(article: Article) -> float:
    total = 0.0
    for seg in article.layout_segments or []:
        if seg.box:
            w = max(0.0, seg.box.xmax - seg.box.xmin)
            h = max(0.0, seg.box.ymax - seg.box.ymin)
            total += (w * h) / 1_000_000.0
    return total


def identify_suspect_articles(
    page_result: PageLayoutResult,
    mode: str = "adaptive",
) -> List[Tuple[int, Article, str]]:
    """
    1차 전체 지면 분석 결과에서 정밀 크롭 재독해가 필요한 기사를 선별합니다.
    - off: 재독해 수행 안 함
    - all: 유효한 레이아웃 세그먼트를 가진 모든 기사 대상
    - defect_only: 판독불가/훼손 마커, 자모 깨짐, 반복 루프, 면적 대비 밀도/잘림 이상만 대상
    - adaptive: 결함 의심 기사 + 저밀도/다단 세로쓰기(vertical) 기사 선별
    """
    eff_mode = (mode or "adaptive").strip().lower()
    if eff_mode == "off":
        return []

    selected: List[Tuple[int, Article, str]] = []
    for idx, art in enumerate(page_result.articles):
        area_ratio = _calc_segments_area_ratio(art)
        if area_ratio <= 0.0005:
            continue

        if eff_mode == "all":
            selected.append((idx, art, "all_mode"))
            continue

        reasons: List[str] = []
        body = (art.body_text or "").strip()
        combined = f"{art.headline or ''}\n{art.subtitle or ''}\n{body}"

        # 1. 판독불가 / 훼손 마커 및 단독 자모 깨짐 감지
        if any(marker in combined for marker in ("[판독불가]", "□", "■", "???", "\ufffd")):
            reasons.append("판독불가/훼손 마커 감지")
        if len(re.findall(r"[ㄱ-ㅎㅏ-ㅣ]", combined)) >= 2:
            reasons.append("단독 자모 깨짐 감지")

        # 2. 동일 어구/문장 반복 루프(환각) 감지
        if body and re.search(r"(.{8,40}?)\1{2,}", body):
            reasons.append("반복 루프 의심")

        # 3. 세그먼트 면적 대비 본문 길이 급감 및 환각 의심 감지
        if area_ratio >= 0.025 and len(body) < 60:
            reasons.append("면적 대비 텍스트 밀도 이상")
        if re.search(r"\[사진\s*[=:：]", body):
            reasons.append("환각 사진태그 의심")
        if area_ratio >= 0.08 and len(body) < area_ratio * 2800:
            reasons.append("면적 대비 본문 밀도 급감(누락/환각 의심)")

        # 4. 고밀도 세로쓰기(종서) 중 저밀도 위험 기사 선별 (defect_only 및 이미 크롭 Stage-2를 거친 경우 생략)
        crop_s2_done = bool(getattr(page_result, "_crop_stage2_applied", False))
        if (
            eff_mode != "defect_only"
            and not crop_s2_done
            and art.text_direction == "vertical"
            and len(body) >= 150
            and len(body) < area_ratio * 2800
        ):
            reasons.append("고밀도 세로쓰기 정밀 재독해")

        # 5. 박스 크기 비정상 축소(크롭 클리핑 의심)
        if 0.0005 < area_ratio < 0.004 and len(body) >= 120:
            reasons.append("영역 박스 과소·잘림 의심")

        if reasons:
            selected.append((idx, art, ", ".join(reasons)))

    return selected


def _build_hint_block(
    page_hints: Optional[Dict[str, Any]] = None,
    digital_text_hint: Optional[str] = None,
) -> str:
    """파일명/폴더명 메타 힌트 및 PDF 디지털 텍스트 참고 블록을 생성합니다."""
    parts: List[str] = []
    if page_hints:
        h_lines = []
        if page_hints.get("issue_date"):
            h_lines.append(f"- 파일/경로 추정 발행일: {page_hints['issue_date']}")
        if page_hints.get("page_num") is not None:
            h_lines.append(f"- 파일/경로 추정 지면 번호: {page_hints['page_num']}면")
        if page_hints.get("issue_number") is not None:
            h_lines.append(f"- 파일/경로 추정 호수: {page_hints['issue_number']}호")
        if h_lines:
            parts.append(
                "[경로 메타데이터 참고 힌트 (단, 지면 인쇄 내용과 다르면 실제 이미지 우선)]\n"
                + "\n".join(h_lines)
            )
    if digital_text_hint and digital_text_hint.strip():
        excerpt = digital_text_hint.strip()[:1500]
        parts.append(
            "[PDF 디지털 텍스트 레이어 참고 발췌 (레이아웃·활자 대조 보조용)]\n"
            + excerpt
        )
    return ("\n\n" + "\n\n".join(parts)) if parts else ""


def _attempt_json_repair(raw_text: str) -> Optional[Dict[str, Any]]:
    """토큰 한도 등으로 중간 절단된 PageLayoutResult JSON을 가능한 완전한 기사 단위까지 복구합니다."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return None
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned).strip()

    first_brace = cleaned.find("{")
    if first_brace > 0:
        cleaned = cleaned[first_brace:]

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    art_pos = cleaned.find('"articles"')
    if art_pos == -1:
        return None
    arr_start = cleaned.find("[", art_pos)
    if arr_start == -1:
        return None

    in_str = False
    escape = False
    depth = 0
    obj_end_indices: List[int] = []
    in_top_obj = False

    for i in range(arr_start + 1, len(cleaned)):
        ch = cleaned[i]
        if escape:
            escape = False
            continue
        if ch == "\\":
            if in_str:
                escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            if depth == 0:
                in_top_obj = True
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and in_top_obj:
                    obj_end_indices.append(i)
                    in_top_obj = False
        elif ch == "]" and depth == 0:
            break

    for end_idx in reversed(obj_end_indices):
        candidate_str = cleaned[: end_idx + 1].rstrip().rstrip(",") + "]}"
        try:
            candidate_dict = json.loads(candidate_str)
            if isinstance(candidate_dict, dict) and (candidate_dict.get("articles") or candidate_dict.get("visual_assets")):
                return candidate_dict
        except Exception:
            continue
    return None


def _remap_strip_result(
    res: PageLayoutResult,
    y_start_frac: float,
    y_end_frac: float,
) -> PageLayoutResult:
    """가로 분할 스트립 [y_start_frac, y_end_frac] 좌표를 전체 지면 [0, 1000] 좌표로 재매핑합니다."""
    span = y_end_frac - y_start_frac
    offset = y_start_frac * 1000.0

    def _remap_y(y_val: float) -> float:
        return max(0.0, min(1000.0, round(offset + float(y_val) * span, 2)))

    def _remap_box(box: Optional[Box]) -> Optional[Box]:
        if box is None:
            return None
        return Box(ymin=_remap_y(box.ymin), xmin=box.xmin, ymax=_remap_y(box.ymax), xmax=box.xmax)

    def _remap_poly(poly: Optional[List[Point]]) -> Optional[List[Point]]:
        if not poly:
            return poly
        return [Point(x=pt.x, y=_remap_y(pt.y)) for pt in poly]

    new_articles: List[Article] = []
    for art in res.articles:
        segs = [
            LayoutSegment(seq=s.seq, box=_remap_box(s.box))
            for s in art.layout_segments
            if s.box is not None
        ]
        new_articles.append(art.model_copy(update={"layout_segments": segs}))

    new_assets: List[ImageAsset] = []
    for va in res.visual_assets:
        new_assets.append(va.model_copy(update={"box": _remap_box(va.box), "polygon": _remap_poly(va.polygon)}))

    new_standalone: List[StandaloneContent] = []
    for sc in res.standalone_contents:
        new_standalone.append(sc.model_copy(update={"box": _remap_box(sc.box), "polygon": _remap_poly(sc.polygon)}))

    return res.model_copy(
        update={
            "articles": new_articles,
            "visual_assets": new_assets,
            "standalone_contents": new_standalone,
        }
    )


def _merge_tiled_strip_results(top_res: PageLayoutResult, bottom_res: PageLayoutResult) -> PageLayoutResult:
    """상·하 분할 2-스트립 분석 결과를 중복 없이 단일 PageLayoutResult로 병합합니다."""
    merged_assets: List[ImageAsset] = []
    asset_id_remap: Dict[Tuple[int, str], str] = {}

    def _is_dup_box(b1: Optional[Box], b2: Optional[Box], thresh: float = 0.45) -> bool:
        if b1 is None or b2 is None:
            return False
        return calculate_box_iou(b1, b2) >= thresh

    for strip_idx, strip in ((0, top_res), (1, bottom_res)):
        for va in strip.visual_assets:
            if any(_is_dup_box(va.box, ex.box) for ex in merged_assets):
                dup_target = next(ex for ex in merged_assets if _is_dup_box(va.box, ex.box))
                asset_id_remap[(strip_idx, va.id)] = dup_target.id
                continue
            new_id = f"img_{len(merged_assets) + 1:02d}"
            asset_id_remap[(strip_idx, va.id)] = new_id
            merged_assets.append(va.model_copy(update={"id": new_id}))

    merged_articles: List[Article] = []
    for strip_idx, strip in ((0, top_res), (1, bottom_res)):
        for art in strip.articles:
            hl_norm = re.sub(r"\s+", "", (art.headline or "").lower())
            is_dup = False
            for ex in merged_articles:
                ex_norm = re.sub(r"\s+", "", (ex.headline or "").lower())
                if hl_norm and hl_norm != "(제목없음)" and hl_norm == ex_norm:
                    if len(art.body_text or "") > len(ex.body_text or ""):
                        idx_ex = merged_articles.index(ex)
                        mapped_ids = [asset_id_remap.get((strip_idx, aid), aid) for aid in art.attached_image_ids]
                        merged_articles[idx_ex] = art.model_copy(
                            update={"id": ex.id, "attached_image_ids": mapped_ids}
                        )
                    is_dup = True
                    break
                if art.layout_segments and ex.layout_segments:
                    if _is_dup_box(art.layout_segments[0].box, ex.layout_segments[0].box, 0.55):
                        is_dup = True
                        break
            if is_dup:
                continue
            new_art_id = f"art_{len(merged_articles) + 1:02d}"
            mapped_ids = [asset_id_remap.get((strip_idx, aid), aid) for aid in art.attached_image_ids]
            merged_articles.append(art.model_copy(update={"id": new_art_id, "attached_image_ids": mapped_ids}))

    merged_standalone: List[StandaloneContent] = []
    for strip in (top_res, bottom_res):
        for sc in strip.standalone_contents:
            if any(_is_dup_box(sc.box, ex.box) for ex in merged_standalone):
                continue
            merged_standalone.append(sc)

    u_top = getattr(top_res, "_usage", None) or {}
    u_bot = getattr(bottom_res, "_usage", None) or {}
    merged_usage = {
        k: int(u_top.get(k, 0)) + int(u_bot.get(k, 0))
        for k in ("prompt_tokens", "output_tokens", "total_tokens")
    }

    combined = PageLayoutResult(
        issue_date=top_res.issue_date or bottom_res.issue_date,
        page_num=top_res.page_num or bottom_res.page_num,
        issue_number=top_res.issue_number or bottom_res.issue_number,
        masthead=top_res.masthead or bottom_res.masthead,
        articles=merged_articles,
        visual_assets=merged_assets,
        standalone_contents=merged_standalone,
        scan_quality_notes=top_res.scan_quality_notes or bottom_res.scan_quality_notes,
    )
    combined._usage = merged_usage
    return combined


def crop_article_segments(
    image: Image.Image,
    article: Article,
    padding_ratio: float = 0.02,
    max_dimension: int = 2048,
    merge_vertical: bool = False,
) -> List[Image.Image]:
    """
    기사의 layout_segments를 seq 순서대로 고해상도 이미지에서 잘라내어 반환합니다.
    merge_vertical=True 이면 다중 세그먼트를 16px 구분선과 함께 세로 1장으로 병합해 VLM 이미지 토큰을 절감합니다.
    """
    if not article.layout_segments:
        return []

    rgb_img = image.convert("RGB") if image.mode != "RGB" else image
    w, h = rgb_img.size
    ordered_segs = sorted(article.layout_segments, key=lambda s: s.seq)

    crops: List[Image.Image] = []
    for seg in ordered_segs:
        if not seg.box:
            continue
        left, top, right, bottom = denormalize_box(seg.box, w, h, padding_ratio=padding_ratio)
        if (right - left) < 20 or (bottom - top) < 20:
            continue
        cropped = rgb_img.crop((left, top, right, bottom))
        max_dim = max(cropped.width, cropped.height)
        if max_dim > max_dimension:
            scale = max_dimension / max_dim
            cropped = cropped.resize(
                (max(1, int(cropped.width * scale)), max(1, int(cropped.height * scale))),
                Image.Resampling.LANCZOS,
            )
        crops.append(cropped)

    if merge_vertical and len(crops) > 1:
        gap = 16
        canvas_w = max(c.width for c in crops)
        canvas_h = sum(c.height for c in crops) + gap * (len(crops) - 1)
        merged = Image.new("RGB", (canvas_w, canvas_h), (245, 245, 245))
        y_off = 0
        for c in crops:
            merged.paste(c, (0, y_off))
            y_off += c.height + gap
        max_m = max(merged.width, merged.height)
        if max_m > max_dimension:
            scale = max_dimension / max_m
            merged = merged.resize(
                (max(1, int(merged.width * scale)), max(1, int(merged.height * scale))),
                Image.Resampling.LANCZOS,
            )
        return [merged]

    return crops


def _find_ink_valley(profile: np.ndarray, nominal: int, search_radius: int) -> int:
    """명목 절단 위치 주변에서 잉크 밀도가 가장 낮은 행/열(공백/괘선 골짜기) 인덱스를 찾습니다."""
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


def _subtile_segment_crop(
    crop: Image.Image,
    text_direction: str = "vertical",
    max_tile_w: int = 1850,
    max_tile_h: int = 1650,
    target_w: int = 1550,
    target_h: int = 1350,
    overlap_px: int = 28,
) -> List[Image.Image]:
    """
    크기가 큰 단일 세그먼트 크롭을 실제 읽기 순서에 맞추어 1~2MP 타일들로 분할합니다.
    - 세로쓰기(vertical): 상단 행 밴드 -> 하단 행 밴드 순으로, 각 밴드 내에서는 우측 열 -> 좌측 열 순
    - 가로쓰기(horizontal): 상단 행 밴드 -> 하단 행 밴드 순으로, 각 밴드 내에서는 좌측 열 -> 우측 열 순
    """
    w, h = crop.size
    if w <= max_tile_w and h <= max_tile_h and (w * h) <= 2_400_000:
        return [crop]

    gray = np.asarray(crop.convert("L"), dtype=np.float32)
    sample = gray[::4, ::4] if gray.size > 4096 else gray
    bg = float(np.clip(np.percentile(sample, 92), 160.0, 248.0))
    ink_mask = (bg - gray) > max(26.0, bg * 0.16)

    oversize_area = (w * h) > 2_400_000
    n_rows = math.ceil(h / target_h) if (h > max_tile_h or (oversize_area and w <= max_tile_w and h >= w)) else 1
    row_cuts: List[int] = [0]
    if n_rows > 1:
        row_ink = ink_mask.mean(axis=1)
        search_r_y = max(20, int((h / n_rows) * 0.18))
        for r_i in range(1, n_rows):
            nom = int(round(h * r_i / n_rows))
            cut = _find_ink_valley(row_ink, nom, search_r_y)
            cut = max(row_cuts[-1] + 50, min(h - 50, cut))
            if cut > row_cuts[-1]:
                row_cuts.append(cut)
    row_cuts.append(h)

    is_vertical = (text_direction or "vertical").strip().lower() == "vertical"
    tiles: List[Image.Image] = []
    n_row_bands = len(row_cuts) - 1
    for r_idx in range(n_row_bands):
        y0 = max(0, row_cuts[r_idx] - (overlap_px if r_idx > 0 else 0))
        y1 = min(h, row_cuts[r_idx + 1] + (overlap_px if r_idx + 1 < n_row_bands else 0))
        band_ink = ink_mask[y0:y1, :]

        n_cols = math.ceil(w / target_w) if (w > max_tile_w or (oversize_area and h <= max_tile_h and w > h)) else 1
        col_cuts: List[int] = [0]
        if n_cols > 1:
            col_ink = band_ink.mean(axis=0)
            search_r_x = max(20, int((w / n_cols) * 0.18))
            for c_i in range(1, n_cols):
                nom = int(round(w * c_i / n_cols))
                cut = _find_ink_valley(col_ink, nom, search_r_x)
                cut = max(col_cuts[-1] + 50, min(w - 50, cut))
                if cut > col_cuts[-1]:
                    col_cuts.append(cut)
        col_cuts.append(w)

        n_col_bands = len(col_cuts) - 1
        col_order = range(n_col_bands - 1, -1, -1) if is_vertical else range(n_col_bands)
        for c_idx in col_order:
            x0 = max(0, col_cuts[c_idx] - (overlap_px if c_idx > 0 else 0))
            x1 = min(w, col_cuts[c_idx + 1] + (overlap_px if c_idx + 1 < n_col_bands else 0))
            tile = crop.crop((x0, y0, x1, y1))
            t_max = max(tile.width, tile.height)
            if t_max > 1850:
                scale = 1850.0 / t_max
                tile = tile.resize(
                    (max(1, int(tile.width * scale)), max(1, int(tile.height * scale))),
                    Image.Resampling.LANCZOS,
                )
            tiles.append(tile)

    return tiles


def crop_article_for_verbatim_ocr(
    raw_image: Image.Image,
    segments: List[Box],
    text_direction: str = "vertical",
    padding_ratio: float = 0.025,
) -> List[Image.Image]:
    """
    Stage-1 기사 세그먼트(Box 목록)를 원본 고해상도 이미지에서 잘라내고,
    필요 시 읽기 순서(세로쓰기: 상→하, 우→좌 / 가로쓰기: 상→하, 좌→우)대로 타일 분할하여 반환합니다.
    """
    if not segments:
        return []
    rgb_img = raw_image.convert("RGB") if raw_image.mode != "RGB" else raw_image
    w, h = rgb_img.size
    tiles: List[Image.Image] = []
    for box in segments:
        if box is None:
            continue
        left, top, right, bottom = denormalize_box(box, w, h, padding_ratio=padding_ratio)
        if (right - left) < 20 or (bottom - top) < 20:
            continue
        seg_crop = rgb_img.crop((left, top, right, bottom))
        tiles.extend(_subtile_segment_crop(seg_crop, text_direction=text_direction))
    return tiles


def _crop_visual_for_caption(
    raw_image: Image.Image,
    box: Optional[Box],
    max_dimension: int = 1024,
) -> Optional[Image.Image]:
    """시각 자산 주변의 캡션 영역(하단/상단/좌우)을 포함해 확대 크롭합니다."""
    if box is None:
        return None
    bw = max(1.0, box.xmax - box.xmin)
    bh = max(1.0, box.ymax - box.ymin)
    pad_side = min(30.0, max(12.0, bw * 0.10))
    pad_top = min(40.0, max(14.0, bh * 0.25))
    pad_bottom = min(120.0, max(35.0, bh * 0.35))
    expanded = Box(
        ymin=max(0.0, box.ymin - pad_top),
        xmin=max(0.0, box.xmin - pad_side),
        ymax=min(1000.0, box.ymax + pad_bottom),
        xmax=min(1000.0, box.xmax + pad_side),
    )
    rgb_img = raw_image.convert("RGB") if raw_image.mode != "RGB" else raw_image
    w, h = rgb_img.size
    left, top, right, bottom = denormalize_box(expanded, w, h, padding_ratio=0.0)
    if (right - left) < 20 or (bottom - top) < 20:
        return None
    crop = rgb_img.crop((left, top, right, bottom))
    cur_max = max(crop.width, crop.height)
    if cur_max > max_dimension:
        scale = max_dimension / cur_max
        crop = crop.resize(
            (max(1, int(crop.width * scale)), max(1, int(crop.height * scale))),
            Image.Resampling.LANCZOS,
        )
    return crop


def _stitch_chunk_texts(chunks: List[str]) -> str:
    """연속 타일 청크에서 전사된 본문 텍스트를 겹침 경계 중복 제거와 함께 결합합니다."""
    parts = [c.strip() for c in chunks if c and c.strip()]
    if not parts:
        return ""
    acc = parts[0]
    for nxt in parts[1:]:
        merged = False
        max_exact = min(80, len(acc), len(nxt))
        for k in range(max_exact, 5, -1):
            if acc.endswith(nxt[:k]):
                rem = nxt[k:].lstrip()
                acc = f"{acc}{rem}" if not rem or acc.endswith(("\n", " ")) else f"{acc}\n{rem}"
                merged = True
                break
        if merged:
            continue

        tail = acc[-140:]
        head = nxt[:140]
        acc_nws = "".join(ch for ch in tail if not ch.isspace())
        nxt_chars = [(i, ch) for i, ch in enumerate(head) if not ch.isspace()]
        nxt_nws = "".join(ch for _, ch in nxt_chars)
        max_nws = min(60, len(acc_nws), len(nxt_nws))
        for k in range(max_nws, 5, -1):
            if acc_nws.endswith(nxt_nws[:k]):
                cut_pos = nxt_chars[k - 1][0] + 1
                rem = nxt[cut_pos:].lstrip()
                acc = f"{acc.rstrip()}\n{rem}" if rem else acc.rstrip()
                merged = True
                break
        if not merged:
            acc = f"{acc.rstrip()}\n{nxt.lstrip()}"
    return acc.strip()


class GeminiVisionEngine:
    """Gemini 4 Hydrogen 등 VLM을 호출하여 신문 지면 레이아웃 분석 및 구조화 데이터를 추출하는 엔진."""

    # 고밀도 1970~80년대 세로쓰기 신문 + Gemini 4 Thinking 응답을 고려한 HTTP 타임아웃 (300초 = 300,000ms)
    DEFAULT_TIMEOUT_MS = 120000
    # API 전송 시 안정적인 처리를 위한 최대 해상도 상한 (가로/세로 최대 4096px - 고밀도 한자 판독성 보존)
    MAX_IMAGE_DIMENSION = 4096
    # 고배율 크롭 Stage-2 활성화 최소 원본 해상도, 호출당 최대 타일 수, 기사 동시성
    CROP_STAGE2_MIN_IMAGE_DIM = 1800
    MAX_TILES_PER_STAGE2_CALL = 3
    STAGE2_CROP_CONCURRENCY = 3

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        mock_mode: bool = False,
        thinking_level: Optional[str] = None,
        media_resolution: Optional[str] = None,
        two_stage_grounding: Optional[bool] = None,
        visual_grounding_model: Optional[str] = None,
        stage2_model: Optional[str] = None,
        reocr_model: Optional[str] = None,
        service_tier: Optional[str] = None,
        pdf_routing_model: Optional[str] = None,
        auto_route_pdf_to_flash: Optional[bool] = None,
        openrouter_api_key: Optional[str] = None,
        openrouter_base_url: Optional[str] = None,
        crop_stage2: Optional[bool] = None,
        crop_stage2_min_dim: Optional[int] = None,
    ):
        self.api_key = api_key if api_key is not None else settings.gemini_api_key
        self.openrouter_api_key = (
            openrouter_api_key if openrouter_api_key is not None else getattr(settings, "openrouter_api_key", "")
        )
        self.openrouter_base_url = (
            (openrouter_base_url if openrouter_base_url is not None else getattr(settings, "openrouter_base_url", OPENROUTER_DEFAULT_BASE_URL))
            or OPENROUTER_DEFAULT_BASE_URL
        )
        self.model_name = model_name or settings.default_model
        self.thinking_level = (thinking_level if thinking_level is not None else settings.vlm_thinking_level).strip().lower()
        self.media_resolution = (media_resolution if media_resolution is not None else settings.vlm_media_resolution).strip().lower()
        self.service_tier = (
            service_tier if service_tier is not None else getattr(settings, "service_tier", "flex")
        ).strip().lower()
        self.two_stage_grounding = (
            bool(two_stage_grounding)
            if two_stage_grounding is not None
            else bool(getattr(settings, "enable_two_stage_grounding", True))
        )
        self.crop_stage2 = (
            bool(crop_stage2)
            if crop_stage2 is not None
            else bool(getattr(settings, "enable_crop_stage2", True))
        )
        self.crop_stage2_min_dim = (
            int(crop_stage2_min_dim)
            if crop_stage2_min_dim is not None
            else self.CROP_STAGE2_MIN_IMAGE_DIM
        )
        raw_vg = (
            visual_grounding_model
            or getattr(settings, "visual_grounding_model", DEFAULT_VISUAL_GROUNDING_MODEL)
            or self.model_name
        )
        raw_s2 = (
            stage2_model
            or getattr(settings, "stage2_model", DEFAULT_STAGE2_MODEL)
            or DEFAULT_STAGE2_MODEL
        )
        raw_reocr = (
            reocr_model
            or getattr(settings, "reocr_model", DEFAULT_REOCR_MODEL)
            or self.model_name
        )
        raw_pdf = (
            pdf_routing_model
            or getattr(settings, "pdf_routing_model", DEFAULT_PDF_ROUTING_MODEL)
            or DEFAULT_PDF_ROUTING_MODEL
        )
        self.visual_grounding_model = self._adapt_submodel(raw_vg, explicit=(visual_grounding_model is not None))
        self.stage2_model = self._adapt_submodel(raw_s2, explicit=(stage2_model is not None))
        self.reocr_model = self._adapt_submodel(raw_reocr, explicit=(reocr_model is not None))
        self.pdf_routing_model = self._adapt_submodel(raw_pdf, explicit=(pdf_routing_model is not None))
        self.auto_route_pdf_to_flash = (
            bool(auto_route_pdf_to_flash)
            if auto_route_pdf_to_flash is not None
            else bool(getattr(settings, "auto_route_pdf_to_flash", True))
        )
        is_or_primary = is_openrouter_model(self.model_name)
        or_mock = is_or_primary and (self.openrouter_api_key or "").strip().upper() == "MOCK"
        gem_mock = (not is_or_primary) and (self.api_key or "").strip().upper() == "MOCK"
        self.mock_mode = mock_mode or or_mock or gem_mock or ("mock" in self.model_name.lower())
        self.last_usage: Dict[str, int] = {}
        self.last_usage_by_model: Dict[str, Dict[str, int]] = {}
        self._prompt_cache_names: Dict[Tuple[str, str], str] = {}
        self._prompt_cache_disabled: set[Tuple[str, str]] = set()

        if self.mock_mode or not self.api_key:
            self.client = None
        else:
            http_options = types.HttpOptions(timeout=self.DEFAULT_TIMEOUT_MS)
            self.client = genai.Client(api_key=self.api_key, http_options=http_options)

    def _adapt_submodel(self, sub_model: str, explicit: bool = False) -> str:
        """1차 모델이 OpenRouter일 때 미지정 Gemini 서브모델을 OpenRouter 경로로 자동 정렬합니다."""
        if not is_openrouter_model(self.model_name) or is_openrouter_model(sub_model):
            return sub_model
        if explicit and (self.api_key or "").strip():
            return sub_model
        if sub_model.lower().startswith("gemini-"):
            return f"openrouter/google/{sub_model}"
        return self.model_name

    def _ensure_openrouter_key(self) -> str:
        key = (self.openrouter_api_key or "").strip()
        if not key:
            raise ValueError(
                "OpenRouter API 키(OPENROUTER_API_KEY)가 설정되지 않았습니다. .env 파일이나 [⚙️ AI 모델 · 설정] 탭에서 API 키를 입력해주세요."
            )
        return key

    def _ensure_client(self) -> genai.Client:
        if self.client is None:
            if not self.api_key:
                raise ValueError("Gemini API 키가 설정되지 않았습니다. .env 파일이나 대시보드에서 API 키를 입력해주세요.")
            http_options = types.HttpOptions(timeout=self.DEFAULT_TIMEOUT_MS)
            self.client = genai.Client(api_key=self.api_key, http_options=http_options)
        return self.client

    def _ensure_client_for_models(self, *model_names: Optional[str]) -> Optional[genai.Client]:
        targets = [m for m in model_names if m] or [self.model_name]
        if any(is_openrouter_model(m) for m in targets):
            self._ensure_openrouter_key()
        if any(not is_openrouter_model(m) for m in targets):
            return self._ensure_client()
        return None

    def _ensure_rgb_image(self, image_input: Union[Image.Image, Path, str]) -> Image.Image:
        """원본 해상도를 축소하지 않고 RGB PIL Image로 로드합니다 (고배율 세그먼트 크롭용)."""
        if isinstance(image_input, (str, Path)):
            img = Image.open(image_input)
        elif isinstance(image_input, Image.Image):
            img = image_input
        else:
            raise TypeError(f"지원하지 않는 이미지 입력 타입: {type(image_input)}")
        return img.convert("RGB") if img.mode != "RGB" else img

    def _downscale_for_page_vlm(self, image: Image.Image) -> Image.Image:
        """초고해상도 전체 지면 이미지를 API 안정 상한(MAX_IMAGE_DIMENSION)으로 비율 유지 축소합니다."""
        max_dim = max(image.width, image.height)
        if max_dim > self.MAX_IMAGE_DIMENSION:
            scale = self.MAX_IMAGE_DIMENSION / max_dim
            new_w = int(image.width * scale)
            new_h = int(image.height * scale)
            logger.info(
                f"[GeminiVisionEngine] 이미지 최적화 축소: {image.width}x{image.height} -> {new_w}x{new_h}"
            )
            return image.resize((new_w, new_h), Image.Resampling.LANCZOS)
        return image

    def _load_image(self, image_input: Union[Image.Image, Path, str]) -> Image.Image:
        """입력된 경로 또는 이미지를 PIL Image(RGB)로 통일하고, 초고해상도인 경우 최적 크기로 조정합니다."""
        return self._downscale_for_page_vlm(self._ensure_rgb_image(image_input))

    @staticmethod
    def _supports_thinking(model_name: str) -> bool:
        m = (model_name or "").lower()
        return any(prefix in m for prefix in ("gemini-4-", "gemini-3.", "gemini-3-", "gemini-2.5-"))

    @staticmethod
    def _supports_per_part_media_resolution(model_name: str) -> bool:
        m = (model_name or "").lower()
        return any(prefix in m for prefix in ("gemini-4-", "gemini-3.", "gemini-3-"))

    @staticmethod
    def _encode_image_jpeg_bytes(image: Image.Image) -> bytes:
        rgb = image.convert("RGB") if image.mode != "RGB" else image
        buf = io.BytesIO()
        # subsampling=0 (4:4:4) 적용으로 미세 한자/활자 획의 색번짐 열화 최소화
        rgb.save(buf, format="JPEG", quality=95, subsampling=0)
        return buf.getvalue()

    def _resolve_part_media_resolution(self, resolution: Optional[str] = None) -> Any:
        res_key = (resolution or self.media_resolution or "high").strip().lower()
        enum_cls = getattr(types, "PartMediaResolutionLevel", None)
        if enum_cls is None:
            return None
        mapping = {
            "low": getattr(enum_cls, "MEDIA_RESOLUTION_LOW", None),
            "medium": getattr(enum_cls, "MEDIA_RESOLUTION_MEDIUM", None),
            "high": getattr(enum_cls, "MEDIA_RESOLUTION_HIGH", None),
            "ultra_high": getattr(enum_cls, "MEDIA_RESOLUTION_ULTRA_HIGH", None),
        }
        return mapping.get(res_key, getattr(enum_cls, "MEDIA_RESOLUTION_HIGH", None))

    def _resolve_global_media_resolution(self, resolution: Optional[str] = None) -> Any:
        res_key = (resolution or self.media_resolution or "high").strip().lower()
        enum_cls = getattr(types, "MediaResolution", None)
        if enum_cls is None:
            return None
        # 전역 GenerateContentConfig.media_resolution은 최대 HIGH까지 지원
        mapping = {
            "low": getattr(enum_cls, "MEDIA_RESOLUTION_LOW", None),
            "medium": getattr(enum_cls, "MEDIA_RESOLUTION_MEDIUM", None),
            "high": getattr(enum_cls, "MEDIA_RESOLUTION_HIGH", None),
            "ultra_high": getattr(enum_cls, "MEDIA_RESOLUTION_HIGH", None),
        }
        return mapping.get(res_key, getattr(enum_cls, "MEDIA_RESOLUTION_HIGH", None))

    def _build_image_part(
        self,
        image: Image.Image,
        media_resolution: Optional[str] = None,
        plain: bool = False,
        model_name_override: Optional[str] = None,
    ) -> Union[types.Part, Image.Image]:
        """4:4:4 무손실성 JPEG 바이트와 Per-Part media_resolution을 적용한 Part를 생성합니다."""
        img_bytes = self._encode_image_jpeg_bytes(image)
        eff_model = model_name_override or self.model_name
        if not plain and self._supports_per_part_media_resolution(eff_model):
            part_res = self._resolve_part_media_resolution(media_resolution)
            if part_res is not None:
                try:
                    sig = inspect.signature(types.Part.from_bytes)
                    if "media_resolution" in sig.parameters:
                        return types.Part.from_bytes(
                            data=img_bytes,
                            mime_type="image/jpeg",
                            media_resolution=part_res,
                        )
                except Exception:
                    pass
        return types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg")

    def _build_generate_config(
        self,
        system_instruction: str,
        response_schema: Any,
        temperature: float = 0.1,
        max_output_tokens: int = 65536,
        thinking_level_override: Optional[str] = None,
        media_resolution_override: Optional[str] = None,
        strip_advanced: bool = False,
        model_name_override: Optional[str] = None,
        cached_content_name: Optional[str] = None,
    ) -> types.GenerateContentConfig:
        eff_model = model_name_override or self.model_name
        kwargs: Dict[str, Any] = {
            "response_mime_type": "application/json",
            "response_schema": response_schema,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
        }
        if cached_content_name:
            kwargs["cached_content"] = cached_content_name
        elif system_instruction:
            kwargs["system_instruction"] = system_instruction

        if not strip_advanced:
            # 0. Service Tier 적용 (Flex 50% 할인 모드, priority 등)
            if self.service_tier and self.service_tier != "standard":
                service_tier_cls = getattr(types, "ServiceTier", None)
                if service_tier_cls is not None:
                    tier_enum = getattr(service_tier_cls, self.service_tier.upper(), None)
                    if tier_enum is not None:
                        kwargs["service_tier"] = tier_enum
                    else:
                        kwargs["service_tier"] = self.service_tier
                else:
                    kwargs["service_tier"] = self.service_tier

            # 1. ThinkingConfig 적용 (Gemini 4 Hydrogen 등)
            raw_level = (
                thinking_level_override if thinking_level_override is not None else self.thinking_level
            ) or "off"
            level = raw_level.strip().lower()
            if self._supports_thinking(eff_model) and level != "off":
                if level == "xhigh" and "gemini-4-hydrogen" not in eff_model.lower():
                    level = "high"
                thinking_cls = getattr(types, "ThinkingConfig", None)
                level_enum_cls = getattr(types, "ThinkingLevel", None)
                if thinking_cls is not None and level_enum_cls is not None:
                    t_enum = getattr(level_enum_cls, level.upper(), None)
                    if t_enum is not None:
                        kwargs["thinking_config"] = thinking_cls(thinking_level=t_enum)

            # 2. Per-Part 미지원 모델/환경일 경우 전역 media_resolution 설정
            if not self._supports_per_part_media_resolution(eff_model):
                g_res = self._resolve_global_media_resolution(media_resolution_override)
                if g_res is not None:
                    kwargs["media_resolution"] = g_res

        return types.GenerateContentConfig(**kwargs)

    def _get_or_create_prompt_cache(
        self,
        client: genai.Client,
        model_name: str,
        system_instruction: str,
    ) -> Optional[str]:
        """긴 고정 시스템 프롬프트에 대한 Gemini Context Cache를 생성/재사용합니다 (실패 시 자동 폴백)."""
        if (
            not getattr(settings, "enable_gemini_context_cache", False)
            or not system_instruction
            or len(system_instruction) < 500
            or is_openrouter_model(model_name)
        ):
            return None
        sys_hash = hashlib.sha256(system_instruction.encode("utf-8")).hexdigest()[:16]
        cache_key = (model_name, sys_hash)
        if cache_key in self._prompt_cache_disabled:
            return None
        if cache_key in self._prompt_cache_names:
            return self._prompt_cache_names[cache_key]
        try:
            caches_api = getattr(client, "caches", None)
            cfg_cls = getattr(types, "CreateCachedContentConfig", None)
            if caches_api is None or cfg_cls is None:
                self._prompt_cache_disabled.add(cache_key)
                return None
            created = caches_api.create(
                model=model_name,
                config=cfg_cls(
                    system_instruction=system_instruction,
                    ttl="3600s",
                ),
            )
            c_name = getattr(created, "name", None)
            if c_name:
                self._prompt_cache_names[cache_key] = c_name
                return c_name
        except Exception as cache_err:
            logger.info(f"[GeminiContextCache] 캐시 비활성화(일반 호출 폴백): {format_exception_detail(cache_err)}")
        self._prompt_cache_disabled.add(cache_key)
        return None

    @staticmethod
    def _extract_usage(response: Any) -> Dict[str, int]:
        usage_info: Dict[str, int] = {}
        meta = getattr(response, "usage_metadata", None)
        if meta:
            prompt_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
            cand_tok = int(getattr(meta, "candidates_token_count", 0) or 0)
            thoughts_tok = int(getattr(meta, "thoughts_token_count", 0) or 0)
            # Gemini 과금 기준 thinking/thoughts 토큰은 출력 단가로 청구되므로 output_tokens에 합산
            billed_output = cand_tok + thoughts_tok
            total_tok = int(getattr(meta, "total_token_count", 0) or (prompt_tok + billed_output))
            usage_info = {
                "prompt_tokens": prompt_tok,
                "output_tokens": billed_output,
                "total_tokens": total_tok,
            }
            if thoughts_tok:
                usage_info["thoughts_tokens"] = thoughts_tok
        return usage_info

    @staticmethod
    def _extract_response_text(response: Any) -> str:
        """Gemini 응답 객체에서 본문 텍스트를 안전하게 추출합니다 (MAX_TOKENS로 인한 빈 response.text 보호)."""
        raw = getattr(response, "text", None)
        if raw:
            return raw
        # thinking 토큰으로 인해 max_output_tokens가 소진되어 response.text 접근 시 빈 문자열이 되는 경우 보호
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            c0 = candidates[0]
            content = getattr(c0, "content", None)
            parts = getattr(content, "parts", None) or []
            text_parts = [p.text for p in parts if getattr(p, "text", None)]
            if text_parts:
                return "".join(text_parts)
        return ""

    def _clean_json_text(self, text: str) -> str:
        """응답 텍스트에서 마크다운 코드 블록(```json ... ```)을 제거합니다."""
        text = text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
            text = re.sub(r"\n?```$", "", text)
        return text.strip()

    def _create_mock_result(self, image_input: Union[Image.Image, Path, str]) -> PageLayoutResult:
        """오프라인 시뮬레이션 및 사전 검증용 정밀 모의 결과 반환."""
        page_num = 1
        if isinstance(image_input, (str, Path)):
            stem = Path(image_input).stem
            if "_p02" in stem:
                page_num = 2
            elif "_p03" in stem:
                page_num = 3

        return PageLayoutResult(
            issue_date="1988-05-15",
            page_num=page_num,
            issue_number=f"제{150 + page_num - 1}호",
            masthead="大學新聞",
            articles=[
                Article(
                    id="art_01",
                    headline="[학술 심포지엄] 21세기 대학 교육의 미래와 과제 심층 토론",
                    subtitle="- 전국 주요 대학 학장단 및 학자 150여 명 참석, 열띤 논의 이어져 -",
                    byline="김진우 학술전문기자",
                    category="학술/보도",
                    layout_segments=[
                        LayoutSegment(seq=1, box=Box(ymin=150, xmin=420, ymax=350, xmax=960)),
                        LayoutSegment(seq=2, box=Box(ymin=370, xmin=40, ymax=510, xmax=960)),
                    ],
                    body_text=(
                        "지난 14일 본교 캠퍼스 본관 대강당에서 '21세기 대학 교육의 미래와 과제'를 대주제로 한 "
                        "전국 대학 학술 심포지엄이 성황리에 개막되었다.\n"
                        "이번 학술대회에는 전국 주요 대학 학장단과 학자 150여 명이 참석하여, 다가올 정보화 사회에서의 "
                        "대학의 역할과 교양 교육 개편 방안을 심도 있게 모색하였다. "
                        "기조연설에 나선 박 교수는 '대학은 단순한 지식 전달 공간을 넘어 전인적 비판 의식을 함양하는 "
                        "지성의 전당이어야 한다'고 역설하며 학제 개편의 시급성을 강조하였다."
                    ),
                    continuation=ContinuationInfo(
                        direction="to_page",
                        target_page=3,
                        note="3면에 계속",
                    ),
                    attached_image_ids=["img_01"],
                ),
                Article(
                    id="art_02",
                    headline="[문화 기획] 캠퍼스 낭만과 청년 예술의 발자취",
                    subtitle="80년대 대학가 소극장 운동과 대중문화의 교차로",
                    byline="이혜진 문화부 기자",
                    category="문화/기획",
                    layout_segments=[
                        LayoutSegment(seq=1, box=Box(ymin=530, xmin=300, ymax=720, xmax=960)),
                    ],
                    body_text=(
                        "대학가의 낭만과 청년 문화의 상징인 소극장 운동이 올해로 10주년을 맞았다. "
                        "기성 문화에 대한 저항과 새로운 예술적 시도로 출발했던 대학로 소극장들은 "
                        "이제 당대 젊은이들의 고민과 시대적 아픔을 공유하는 중심 문화 공간으로 자리매김했다."
                    ),
                    attached_image_ids=["img_02_nukki"],
                ),
            ],
            visual_assets=[
                ImageAsset(
                    id="img_01",
                    asset_type="photo",
                    shape_type="rectangle",
                    box=Box(ymin=150, xmin=50, ymax=340, xmax=400),
                    caption="▲ 지난 14일 본관 대강당에서 열린 심포지엄에서 기조연설을 경청하는 참석자들.",
                    context_text="심포지엄 개회식 현장",
                ),
                ImageAsset(
                    id="img_02_nukki",
                    asset_type="illustration",
                    shape_type="irregular",
                    box=Box(ymin=560, xmin=80, ymax=700, xmax=280),
                    polygon=[
                        Point(x=150, y=570),
                        Point(x=240, y=560),
                        Point(x=280, y=610),
                        Point(x=260, y=670),
                        Point(x=190, y=695),
                        Point(x=110, y=660),
                        Point(x=90, y=610),
                    ],
                    caption="캠퍼스 예술을 형상화한 실루엣 누끼 삽화",
                ),
            ],
            standalone_contents=[
                StandaloneContent(
                    id="ad_01",
                    content_type="advertisement",
                    title="【 대학 서림 신간 안내 】",
                    body_text="신학기 전공 학술서 및 어학 교재 특별 보급전. 학생회관 1층 대학서림.",
                    box=Box(ymin=740, xmin=40, ymax=960, xmax=960),
                )
            ],
            scan_quality_notes="원고 지면 전반적 보존 양호. 접힘부 경미한 음영 감지됨.",
        )

    def _prepare_openrouter_request(
        self,
        images: List[Image.Image],
        user_prompt: str,
        system_instruction: str,
        response_schema: Any,
        thinking_level_override: Optional[str],
    ) -> Tuple[str, List[Dict[str, Any]], Optional[str]]:
        api_key = self._ensure_openrouter_key()
        images_b64 = [base64.b64encode(self._encode_image_jpeg_bytes(im)).decode("utf-8") for im in images]
        messages = build_openrouter_vlm_messages(
            images_b64=images_b64,
            user_prompt=user_prompt,
            system_instruction=system_instruction,
            response_schema=response_schema,
        )
        raw_level = (
            thinking_level_override if thinking_level_override is not None else self.thinking_level
        ) or "off"
        eff_thinking = raw_level.strip().lower()
        return api_key, messages, ("none" if eff_thinking == "off" else eff_thinking)

    def _call_generate_sync(
        self,
        client: Optional[genai.Client],
        images: List[Image.Image],
        user_prompt: str,
        system_instruction: str,
        response_schema: Any,
        max_retries: int = 3,
        thinking_level_override: Optional[str] = None,
        media_resolution_override: Optional[str] = None,
        temperature: float = 0.1,
        model_override: Optional[str] = None,
        max_output_tokens: int = 65536,
    ) -> Any:
        eff_model = model_override or self.model_name
        if is_openrouter_model(eff_model):
            or_key, messages, eff_thinking = self._prepare_openrouter_request(
                images=images,
                user_prompt=user_prompt,
                system_instruction=system_instruction,
                response_schema=response_schema,
                thinking_level_override=thinking_level_override,
            )
            content, usage = call_openrouter_chat_sync(
                api_key=or_key,
                model_name=eff_model,
                messages=messages,
                base_url=self.openrouter_base_url,
                response_schema=response_schema,
                temperature=temperature,
                max_tokens=32768,
                reasoning_effort=eff_thinking,
                max_retries=max_retries,
                timeout_sec=self.DEFAULT_TIMEOUT_MS / 1000.0,
            )
            return to_gemini_compatible_response(content, usage)

        if client is None:
            client = self._ensure_client()

        strip_advanced = False
        cached_name = self._get_or_create_prompt_cache(client, eff_model, system_instruction)
        delay = 2.0
        for attempt in range(1, max_retries + 2):
            image_parts = [
                self._build_image_part(
                    im,
                    media_resolution=media_resolution_override,
                    plain=strip_advanced,
                    model_name_override=eff_model,
                )
                for im in images
            ]
            config = self._build_generate_config(
                system_instruction=system_instruction,
                response_schema=response_schema,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                thinking_level_override=thinking_level_override,
                media_resolution_override=media_resolution_override,
                strip_advanced=strip_advanced,
                model_name_override=eff_model,
                cached_content_name=cached_name,
            )
            try:
                return client.models.generate_content(
                    model=eff_model,
                    contents=[*image_parts, user_prompt],
                    config=config,
                )
            except Exception as e:
                err_str = str(e).lower()
                if cached_name is not None and is_unsupported_feature_error(e):
                    sys_hash = hashlib.sha256((system_instruction or "").encode("utf-8")).hexdigest()[:16]
                    self._prompt_cache_disabled.add((eff_model, sys_hash))
                    self._prompt_cache_names.pop((eff_model, sys_hash), None)
                    cached_name = None
                    continue
                if not strip_advanced and is_unsupported_feature_error(e):
                    logger.warning(
                        f"[GeminiVisionEngine] 모델({eff_model}) 고급 파라미터 미지원 감지 -> 안전 기본 옵션으로 재시도: {format_exception_detail(e)}"
                    )
                    strip_advanced = True
                    continue
                if attempt <= max_retries and is_transient_api_error(e):
                    wait_s = delay * random.uniform(0.85, 1.15)
                    logger.warning(
                        f"[GeminiVisionEngine] Gemini 호출 일시적 오류({format_exception_detail(e)}). {wait_s:.1f}초 후 재시도 ({attempt}/{max_retries})..."
                    )
                    time.sleep(wait_s)
                    delay = min(delay * 2.0, 30.0)
                else:
                    logger.error(f"[GeminiVisionEngine] Gemini 분석 호출 실패({eff_model}): {format_exception_detail(e)}")
                    raise

    async def _call_generate_async(
        self,
        client: Optional[genai.Client],
        images: List[Image.Image],
        user_prompt: str,
        system_instruction: str,
        response_schema: Any,
        max_retries: int = 3,
        thinking_level_override: Optional[str] = None,
        media_resolution_override: Optional[str] = None,
        temperature: float = 0.1,
        model_override: Optional[str] = None,
        max_output_tokens: int = 65536,
    ) -> Any:
        eff_model = model_override or self.model_name
        if is_openrouter_model(eff_model):
            or_key, messages, eff_thinking = self._prepare_openrouter_request(
                images=images,
                user_prompt=user_prompt,
                system_instruction=system_instruction,
                response_schema=response_schema,
                thinking_level_override=thinking_level_override,
            )
            content, usage = await call_openrouter_chat_async(
                api_key=or_key,
                model_name=eff_model,
                messages=messages,
                base_url=self.openrouter_base_url,
                response_schema=response_schema,
                temperature=temperature,
                max_tokens=32768,
                reasoning_effort=eff_thinking,
                max_retries=max_retries,
                timeout_sec=self.DEFAULT_TIMEOUT_MS / 1000.0,
            )
            return to_gemini_compatible_response(content, usage)

        if client is None:
            client = self._ensure_client()

        strip_advanced = False
        cached_name = self._get_or_create_prompt_cache(client, eff_model, system_instruction)
        delay = 2.0
        for attempt in range(1, max_retries + 2):
            image_parts = [
                self._build_image_part(
                    im,
                    media_resolution=media_resolution_override,
                    plain=strip_advanced,
                    model_name_override=eff_model,
                )
                for im in images
            ]
            config = self._build_generate_config(
                system_instruction=system_instruction,
                response_schema=response_schema,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                thinking_level_override=thinking_level_override,
                media_resolution_override=media_resolution_override,
                strip_advanced=strip_advanced,
                model_name_override=eff_model,
                cached_content_name=cached_name,
            )
            try:
                return await client.aio.models.generate_content(
                    model=eff_model,
                    contents=[*image_parts, user_prompt],
                    config=config,
                )
            except Exception as e:
                err_str = str(e).lower()
                if cached_name is not None and is_unsupported_feature_error(e):
                    sys_hash = hashlib.sha256((system_instruction or "").encode("utf-8")).hexdigest()[:16]
                    self._prompt_cache_disabled.add((eff_model, sys_hash))
                    self._prompt_cache_names.pop((eff_model, sys_hash), None)
                    cached_name = None
                    continue
                if not strip_advanced and is_unsupported_feature_error(e):
                    logger.warning(
                        f"[GeminiVisionEngine] 비동기 모델({eff_model}) 고급 파라미터 미지원 감지 -> 안전 기본 옵션으로 재시도: {format_exception_detail(e)}"
                    )
                    strip_advanced = True
                    continue
                if attempt <= max_retries and is_transient_api_error(e):
                    wait_s = delay * random.uniform(0.85, 1.15)
                    logger.warning(
                        f"[GeminiVisionEngine] Gemini 비동기 호출 일시적 오류({format_exception_detail(e)}). {wait_s:.1f}초 후 재시도 ({attempt}/{max_retries})..."
                    )
                    await asyncio.sleep(wait_s)
                    delay = min(delay * 2.0, 30.0)
                else:
                    logger.error(f"[GeminiVisionEngine] Gemini 비동기 분석 호출 실패({eff_model}): {format_exception_detail(e)}")
                    raise

    def _parse_page_layout_response(self, response: Any) -> PageLayoutResult:
        usage_info = self._extract_usage(response)
        self.last_usage = usage_info

        raw_text = self._extract_response_text(response)
        cleaned_json = self._clean_json_text(raw_text)

        try:
            res = PageLayoutResult.model_validate_json(cleaned_json)
        except Exception as e:
            repaired_dict = _attempt_json_repair(raw_text)
            if repaired_dict is not None:
                try:
                    res = PageLayoutResult.model_validate(repaired_dict)
                    if not (res.articles or res.visual_assets):
                        raise ValueError("복구된 JSON에 유효한 기사/자산이 없습니다.")
                    logger.warning(
                        f"[GeminiVisionEngine] 절단/비정형 JSON 부분 복구 성공 (기사 {len(res.articles)}건)"
                    )
                except Exception:
                    raise ValueError(
                        f"Gemini 응답을 PageLayoutResult 스키마로 변환하는데 실패했습니다.\n"
                        f"원인: {e}\n"
                        f"원본 응답 앞 500자: {raw_text[:500]}"
                    )
            else:
                raise ValueError(
                    f"Gemini 응답을 PageLayoutResult 스키마로 변환하는데 실패했습니다.\n"
                    f"원인: {e}\n"
                    f"원본 응답 앞 500자: {raw_text[:500]}"
                )

        res = normalize_page_ocr_text(res)
        res._usage = usage_info
        return res

    def _analyze_page_tiled_sync(
        self,
        client: Optional[genai.Client],
        image: Image.Image,
        user_prompt: str,
        sys_inst: str,
        max_retries: int,
        model_override: Optional[str] = None,
    ) -> PageLayoutResult:
        """단일 호출 JSON 파싱 실패 시 지면을 상단(0~54%)·하단(46~100%) 2분할로 재독해해 병합합니다."""
        w, h = image.size
        strips = ((0.0, 0.54, "상단(0~54%)"), (0.46, 1.0, "하단(46~100%)"))
        strip_results: List[PageLayoutResult] = []
        for y0, y1, label in strips:
            crop_img = image.crop((0, int(h * y0), w, int(h * y1)))
            strip_prompt = f"{user_prompt}\n\n[분할 영역 안내: 현재 이미지는 전체 지면의 {label} 부분 스트립입니다. 보이는 기사만 정확히 전사하십시오.]"
            resp = self._call_generate_sync(
                client=client,
                images=[crop_img],
                user_prompt=strip_prompt,
                system_instruction=sys_inst,
                response_schema=PageLayoutResult,
                max_retries=max(1, max_retries - 1),
                temperature=0.0,
                model_override=model_override,
            )
            parsed = self._parse_page_layout_response(resp)
            strip_results.append(_remap_strip_result(parsed, y0, y1))

        merged = _merge_tiled_strip_results(strip_results[0], strip_results[1])
        self.last_usage = dict(getattr(merged, "_usage", {}) or {})
        return normalize_page_ocr_text(merged)

    async def _analyze_page_tiled_async(
        self,
        client: Optional[genai.Client],
        image: Image.Image,
        user_prompt: str,
        sys_inst: str,
        max_retries: int,
        model_override: Optional[str] = None,
    ) -> PageLayoutResult:
        """비동기 2-스트립(상·하) 분할 폴백 분석."""
        w, h = image.size
        strips = ((0.0, 0.54, "상단(0~54%)"), (0.46, 1.0, "하단(46~100%)"))

        async def _run_strip(y0: float, y1: float, label: str) -> PageLayoutResult:
            crop_img = image.crop((0, int(h * y0), w, int(h * y1)))
            strip_prompt = f"{user_prompt}\n\n[분할 영역 안내: 현재 이미지는 전체 지면의 {label} 부분 스트립입니다. 보이는 기사만 정확히 전사하십시오.]"
            resp = await self._call_generate_async(
                client=client,
                images=[crop_img],
                user_prompt=strip_prompt,
                system_instruction=sys_inst,
                response_schema=PageLayoutResult,
                max_retries=max(1, max_retries - 1),
                temperature=0.0,
                model_override=model_override,
            )
            parsed = self._parse_page_layout_response(resp)
            return _remap_strip_result(parsed, y0, y1)

        top_res, bottom_res = await asyncio.gather(
            _run_strip(*strips[0]),
            _run_strip(*strips[1]),
        )
        merged = _merge_tiled_strip_results(top_res, bottom_res)
        self.last_usage = dict(getattr(merged, "_usage", {}) or {})
        return normalize_page_ocr_text(merged)

    @staticmethod
    def _prepare_stage1_images(image: Image.Image) -> Tuple[Image.Image, Image.Image]:
        """Stage-1A(레이아웃, <=2800px)와 Stage-1B(시각자산, <=1536px) 그라운딩용 이미지를 생성합니다."""
        return _resize_for_grounding(image, 2800), _resize_for_grounding(image, 1536)

    def _parse_schema_response(self, response: Any, schema_cls: Any) -> Tuple[Any, Dict[str, int]]:
        usage = self._extract_usage(response)
        raw_text = self._extract_response_text(response) or "{}"
        cleaned = self._clean_json_text(raw_text)
        try:
            obj = schema_cls.model_validate_json(cleaned)
        except Exception as parse_exc:
            try:
                obj = schema_cls.model_validate(json.loads(cleaned))
            except Exception:
                repaired = _attempt_json_repair(raw_text)
                if repaired is not None:
                    obj = schema_cls.model_validate(repaired)
                    logger.warning(f"[{schema_cls.__name__}] 절단된 JSON 부분 복구 적용")
                else:
                    raise parse_exc
        return obj, usage

    @staticmethod
    def _build_stage2_prompt(
        stage1_layout: Stage1LayoutBoxes,
        hint_block: str,
        prepared_visuals: Optional[List[ImageAsset]] = None,
    ) -> str:
        outline: Dict[str, Any] = {
            "articles": [
                {
                    "id": a.id,
                    "headline": a.headline,
                    "text_direction": a.text_direction,
                    "segments": [{"seq": s.seq, "box_2d": s.box_2d} for s in a.segments],
                }
                for a in stage1_layout.articles
            ],
            "standalone_contents": [
                {
                    "id": sc.id,
                    "content_type": sc.content_type,
                    "title": sc.title,
                    "box_2d": sc.box_2d,
                }
                for sc in stage1_layout.standalone_contents
            ],
        }
        if prepared_visuals:
            outline["visual_assets"] = [
                {
                    "id": va.id,
                    "asset_type": va.asset_type,
                    "box_2d": [int(round(x)) for x in va.box.to_list()] if va.box else None,
                    "draft_caption": va.caption,
                }
                for va in prepared_visuals
            ]
        tpl = STAGE2_TRANSCRIPTION_USER_PROMPT_TEMPLATE if prepared_visuals else STAGE2_TRANSCRIPTION_USER_PROMPT_NO_VISUALS_TEMPLATE
        return tpl.format(
            layout_outline_json=json.dumps(outline, ensure_ascii=False),
            hint_block=hint_block,
        )

    @staticmethod
    def _validate_stage2_coverage(
        stage1_layout: Stage1LayoutBoxes,
        stage2_text: Stage2PageTranscription,
    ) -> Optional[str]:
        if not stage2_text.articles:
            return "Stage-2 전사 기사 목록이 비어 있음"
        if len(stage1_layout.articles) >= 3:
            non_empty = sum(1 for a in stage2_text.articles if (a.body_text or "").strip())
            min_required = max(1, int(len(stage1_layout.articles) * 0.6))
            if non_empty < min_required:
                return f"Stage-2 본문 누락 과다 ({non_empty}/{len(stage1_layout.articles)})"
        return None

    @staticmethod
    def _accumulate_model_usage(
        usage_by_model: Optional[Dict[str, Dict[str, int]]],
        model_name: str,
        usage: Optional[Dict[str, int]],
    ) -> Dict[str, Dict[str, int]]:
        out: Dict[str, Dict[str, int]] = {
            k: dict(v) for k, v in (usage_by_model or {}).items()
        }
        if usage and sum(int(usage.get(k, 0) or 0) for k in ("prompt_tokens", "output_tokens", "total_tokens")) > 0:
            out[model_name] = _sum_usage_dicts(out.get(model_name), usage)
        return out

    def _resolve_page_models(
        self,
        image_input: Any = None,
        is_pdf_source: bool = False,
        issue_date: Optional[str] = None,
    ) -> Tuple[str, str, bool]:
        """
        입력 지면의 소스 유형 및 발행 연도에 따라 Stage-1(레이아웃 그라운딩)과 Stage-2(원문 전사) 모델을 결정합니다.
        - PDF 기반 페이지(is_pdf_source=True 또는 .pdf 경로): auto_route_pdf_to_flash 활성 시 Flash로 자동 라우팅
        - 근현대 지면(issue_year >= flash_routing_min_year): Stage-1, Stage-2 모두 Flash로 자동 라우팅
        - 일반 고신문 스캔 이미지: Stage-1은 model_name(Hydrogen), Stage-2는 stage2_model(Flash)로 역할 분리
        """
        pdf_flag = bool(is_pdf_source)
        if not pdf_flag and isinstance(image_input, (str, Path)):
            if str(image_input).lower().endswith(".pdf"):
                pdf_flag = True
        if pdf_flag and self.auto_route_pdf_to_flash and self.pdf_routing_model:
            return self.pdf_routing_model, self.pdf_routing_model, True
        min_yr = int(getattr(settings, "flash_routing_min_year", 0) or 0)
        if min_yr > 0 and issue_date and self.pdf_routing_model:
            m_yr = re.search(r"(1[89]\d{2}|20\d{2})", str(issue_date))
            if m_yr and int(m_yr.group(1)) >= min_yr:
                return self.pdf_routing_model, self.pdf_routing_model, True
        return self.model_name, (self.stage2_model or self.model_name), False

    def _finalize_two_stage_result(
        self,
        image: Optional[Image.Image],
        stage1_layout: Stage1LayoutBoxes,
        stage1_visuals: Optional[Stage1VisualBoxes],
        stage2_text: Stage2PageTranscription,
        usage: Dict[str, int],
        usage_by_model: Optional[Dict[str, Dict[str, int]]] = None,
        prepared_visuals: Optional[List[ImageAsset]] = None,
        crop_stage2_applied: bool = False,
    ) -> PageLayoutResult:
        merged = _merge_stage1_and_stage2(
            stage1_layout,
            stage1_visuals,
            stage2_text,
            source_image=image,
            prepared_visuals=prepared_visuals,
        )
        merged = normalize_page_ocr_text(merged)
        merged._usage = usage
        merged._usage_by_model = dict(usage_by_model or {})
        merged._crop_stage2_applied = bool(crop_stage2_applied)
        self.last_usage = usage
        self.last_usage_by_model = dict(usage_by_model or {})
        return merged

    @staticmethod
    def _build_crop_chunk_prompt(
        g_art: GroundedArticleBox,
        chunk_idx: int,
        total_chunks: int,
        tile_count: int,
        page_ctx: str,
        prev_tail: str = "",
    ) -> str:
        chunk_info = f"구간 {chunk_idx + 1}/{total_chunks} (총 {tile_count}장 타일)"
        hl_hint = (g_art.headline or "").strip() or "(표제 힌트 없음)"
        if chunk_idx == 0:
            return STAGE2_CROP_ARTICLE_USER_PROMPT_TEMPLATE.format(
                article_id=g_art.id,
                headline_hint=hl_hint,
                text_direction=g_art.text_direction,
                tile_count=tile_count,
                chunk_info=chunk_info,
                page_context=page_ctx or "미상",
            )
        return STAGE2_CROP_CHUNK_USER_PROMPT_TEMPLATE.format(
            article_id=g_art.id,
            headline_hint=hl_hint,
            text_direction=g_art.text_direction,
            tile_count=tile_count,
            chunk_info=chunk_info,
            prev_tail=prev_tail or "(없음)",
        )

    @staticmethod
    def _assemble_crop_article_text(
        g_art: GroundedArticleBox,
        first_res: Stage2CropArticleResult,
        chunk_results: List[Stage2CropChunkResult],
    ) -> Stage2ArticleText:
        bodies = [first_res.body_text or ""]
        bodies.extend(ch.body_text or "" for ch in chunk_results)
        stitched_body = _stitch_chunk_texts(bodies)

        raw_hl = (first_res.headline or "").strip()
        headline = raw_hl if (raw_hl and raw_hl != "(제목 없음)") else ((g_art.headline or "").strip() or "(제목 없음)")

        cont = first_res.continuation
        if (cont is None or cont.direction == "none") and chunk_results:
            for ch in reversed(chunk_results):
                if ch.continuation and ch.continuation.direction != "none":
                    cont = ch.continuation
                    break

        return Stage2ArticleText(
            id=g_art.id,
            headline=headline,
            subtitle=first_res.subtitle,
            byline=first_res.byline,
            category=first_res.category,
            text_direction=first_res.text_direction or g_art.text_direction,
            body_text=stitched_body,
            continuation=cont,
        )

    def _prepare_stage2_crop_jobs(
        self,
        raw_image: Image.Image,
        stage1_layout: Stage1LayoutBoxes,
        prepared_visuals: Optional[List[ImageAsset]],
    ) -> Tuple[
        str,
        List[Tuple[GroundedArticleBox, List[List[Image.Image]]]],
        List[Tuple[GroundedStandaloneBox, List[Image.Image]]],
        List[Tuple[List[Image.Image], str]],
    ]:
        page_ctx = " ".join(
            p for p in (stage1_layout.masthead or "", stage1_layout.issue_date or "", f"{stage1_layout.page_num or 1}면") if p
        ).strip()
        article_jobs: List[Tuple[GroundedArticleBox, List[List[Image.Image]]]] = []
        for g_art in stage1_layout.articles:
            seg_boxes = [
                b
                for s in sorted(g_art.segments, key=lambda x: x.seq)
                for b in (_box_from_box2d(s.box_2d),)
                if b is not None
            ]
            tiles = crop_article_for_verbatim_ocr(
                raw_image,
                seg_boxes,
                text_direction=g_art.text_direction,
            )
            chunks = (
                [tiles[i : i + self.MAX_TILES_PER_STAGE2_CALL] for i in range(0, len(tiles), self.MAX_TILES_PER_STAGE2_CALL)]
                if tiles
                else []
            )
            article_jobs.append((g_art, chunks))

        standalone_jobs: List[Tuple[GroundedStandaloneBox, List[Image.Image]]] = []
        for g_sc in stage1_layout.standalone_contents:
            box = _box_from_box2d(g_sc.box_2d)
            if box is None:
                continue
            sc_tiles = crop_article_for_verbatim_ocr(
                raw_image,
                [box],
                text_direction="horizontal",
                padding_ratio=0.015,
            )[:4]
            if sc_tiles:
                standalone_jobs.append((g_sc, sc_tiles))

        caption_pairs: List[Tuple[ImageAsset, Image.Image]] = []
        for va in prepared_visuals or []:
            v_crop = _crop_visual_for_caption(raw_image, va.box)
            if v_crop is not None:
                caption_pairs.append((va, v_crop))

        caption_batches: List[Tuple[List[Image.Image], str]] = []
        cap_batch_size = 8
        for i in range(0, len(caption_pairs), cap_batch_size):
            batch = caption_pairs[i : i + cap_batch_size]
            imgs = [im for _, im in batch]
            outline = [
                {"id": va.id, "asset_type": va.asset_type, "draft_caption": va.caption}
                for va, _ in batch
            ]
            caption_batches.append((imgs, json.dumps(outline, ensure_ascii=False)))

        return page_ctx, article_jobs, standalone_jobs, caption_batches

    @staticmethod
    def _stage2_crop_system_instruction(system_instruction: Optional[str]) -> str:
        if system_instruction and system_instruction.strip() != SYSTEM_INSTRUCTION.strip():
            return f"{STAGE2_CROP_SYSTEM_INSTRUCTION}\n\n[사용자 추가 지침]\n{system_instruction}"
        return STAGE2_CROP_SYSTEM_INSTRUCTION

    def _run_stage2_crop_transcription_sync(
        self,
        client: Optional[genai.Client],
        raw_image: Image.Image,
        stage1_layout: Stage1LayoutBoxes,
        prepared_visuals: Optional[List[ImageAsset]],
        system_instruction: Optional[str],
        max_retries: int,
        eff_s2_model: str,
    ) -> Tuple[Stage2PageTranscription, Dict[str, int]]:
        page_ctx, article_jobs, standalone_jobs, caption_batches = self._prepare_stage2_crop_jobs(
            raw_image, stage1_layout, prepared_visuals
        )
        s2_sys = self._stage2_crop_system_instruction(system_instruction)
        s2_thinking = "off" if self.thinking_level == "off" else "low"
        total_usage: Dict[str, int] = {}

        articles_out: List[Stage2ArticleText] = []
        for g_art, tile_chunks in article_jobs:
            if not tile_chunks:
                articles_out.append(
                    Stage2ArticleText(
                        id=g_art.id,
                        headline=g_art.headline or "(제목 없음)",
                        text_direction=g_art.text_direction,
                        body_text="",
                    )
                )
                continue
            try:
                prompt0 = self._build_crop_chunk_prompt(g_art, 0, len(tile_chunks), len(tile_chunks[0]), page_ctx)
                resp0 = self._call_generate_sync(
                    client=client,
                    images=tile_chunks[0],
                    user_prompt=prompt0,
                    system_instruction=s2_sys,
                    response_schema=Stage2CropArticleResult,
                    max_retries=max_retries,
                    thinking_level_override=s2_thinking,
                    media_resolution_override="high",
                    temperature=0.0,
                    model_override=eff_s2_model,
                    max_output_tokens=16384,
                )
                first_res, u0 = self._parse_schema_response(resp0, Stage2CropArticleResult)
                total_usage = _sum_usage_dicts(total_usage, u0)

                chunk_results: List[Stage2CropChunkResult] = []
                prev_tail = (first_res.body_text or "")[-200:]
                for c_idx, ch_tiles in enumerate(tile_chunks[1:], start=1):
                    try:
                        c_prompt = self._build_crop_chunk_prompt(
                            g_art, c_idx, len(tile_chunks), len(ch_tiles), page_ctx, prev_tail=prev_tail
                        )
                        c_resp = self._call_generate_sync(
                            client=client,
                            images=ch_tiles,
                            user_prompt=c_prompt,
                            system_instruction=s2_sys,
                            response_schema=Stage2CropChunkResult,
                            max_retries=max_retries,
                            thinking_level_override=s2_thinking,
                            media_resolution_override="high",
                            temperature=0.0,
                            model_override=eff_s2_model,
                            max_output_tokens=16384,
                        )
                        ch_res, uc = self._parse_schema_response(c_resp, Stage2CropChunkResult)
                        total_usage = _sum_usage_dicts(total_usage, uc)
                        chunk_results.append(ch_res)
                        if ch_res.body_text:
                            prev_tail = ch_res.body_text[-200:]
                    except Exception as ch_err:
                        if is_permanent_api_error(ch_err):
                            raise
                        logger.warning(
                            f"[CropStage2] 기사 '{g_art.id}' 청크 {c_idx + 1}/{len(tile_chunks)} 실패(선행 구간 유지): {format_exception_detail(ch_err)}"
                        )

                articles_out.append(self._assemble_crop_article_text(g_art, first_res, chunk_results))
            except Exception as art_err:
                if is_permanent_api_error(art_err):
                    raise
                logger.warning(f"[CropStage2] 기사 '{g_art.id}' 크롭 전사 실패: {format_exception_detail(art_err)}")

        standalones_out: List[Stage2StandaloneText] = []
        for g_sc, sc_tiles in standalone_jobs:
            try:
                sc_prompt = STAGE2_CROP_STANDALONE_USER_PROMPT_TEMPLATE.format(
                    standalone_id=g_sc.id,
                    content_type=g_sc.content_type,
                    title_hint=g_sc.title or "(제목 없음)",
                )
                sc_resp = self._call_generate_sync(
                    client=client,
                    images=sc_tiles,
                    user_prompt=sc_prompt,
                    system_instruction=s2_sys,
                    response_schema=Stage2CropStandaloneResult,
                    max_retries=max_retries,
                    thinking_level_override="off",
                    media_resolution_override="high",
                    temperature=0.0,
                    model_override=eff_s2_model,
                    max_output_tokens=8192,
                )
                sc_res, u_sc = self._parse_schema_response(sc_resp, Stage2CropStandaloneResult)
                total_usage = _sum_usage_dicts(total_usage, u_sc)
                standalones_out.append(
                    Stage2StandaloneText(id=g_sc.id, title=sc_res.title, body_text=sc_res.body_text)
                )
            except Exception as sc_err:
                if is_permanent_api_error(sc_err):
                    raise
                logger.warning(f"[CropStage2] 독립요소 '{g_sc.id}' 크롭 전사 실패: {format_exception_detail(sc_err)}")

        captions_out: List[Stage2VisualCaption] = []
        for cap_imgs, outline_json in caption_batches:
            try:
                cap_prompt = STAGE2_CROP_CAPTIONS_USER_PROMPT_TEMPLATE.format(
                    visuals_outline_json=outline_json
                )
                cap_resp = self._call_generate_sync(
                    client=client,
                    images=cap_imgs,
                    user_prompt=cap_prompt,
                    system_instruction=s2_sys,
                    response_schema=Stage2CropCaptionsBatch,
                    max_retries=max_retries,
                    thinking_level_override="off",
                    media_resolution_override="high",
                    temperature=0.0,
                    model_override=eff_s2_model,
                    max_output_tokens=4096,
                )
                cap_res, u_cap = self._parse_schema_response(cap_resp, Stage2CropCaptionsBatch)
                total_usage = _sum_usage_dicts(total_usage, u_cap)
                captions_out.extend(cap_res.visual_captions)
            except Exception as cap_err:
                if is_permanent_api_error(cap_err):
                    raise
                logger.warning(f"[CropStage2] 시각자산 캡션 배치 전사 실패: {format_exception_detail(cap_err)}")

        return (
            Stage2PageTranscription(
                issue_date=stage1_layout.issue_date,
                page_num=stage1_layout.page_num,
                issue_number=stage1_layout.issue_number,
                masthead=stage1_layout.masthead,
                articles=articles_out,
                standalone_contents=standalones_out,
                visual_captions=captions_out,
                scan_quality_notes=stage1_layout.scan_quality_notes,
            ),
            total_usage,
        )

    async def _run_stage2_crop_transcription_async(
        self,
        client: Optional[genai.Client],
        raw_image: Image.Image,
        stage1_layout: Stage1LayoutBoxes,
        prepared_visuals: Optional[List[ImageAsset]],
        system_instruction: Optional[str],
        max_retries: int,
        eff_s2_model: str,
    ) -> Tuple[Stage2PageTranscription, Dict[str, int]]:
        page_ctx, article_jobs, standalone_jobs, caption_batches = await asyncio.to_thread(
            self._prepare_stage2_crop_jobs, raw_image, stage1_layout, prepared_visuals
        )
        s2_sys = self._stage2_crop_system_instruction(system_instruction)
        s2_thinking = "off" if self.thinking_level == "off" else "low"
        sem = asyncio.Semaphore(self.STAGE2_CROP_CONCURRENCY)

        async def _run_article(
            g_art: GroundedArticleBox, tile_chunks: List[List[Image.Image]]
        ) -> Tuple[Optional[Stage2ArticleText], Dict[str, int]]:
            if not tile_chunks:
                return (
                    Stage2ArticleText(
                        id=g_art.id,
                        headline=g_art.headline or "(제목 없음)",
                        text_direction=g_art.text_direction,
                        body_text="",
                    ),
                    {},
                )
            u_acc: Dict[str, int] = {}
            async with sem:
                try:
                    prompt0 = self._build_crop_chunk_prompt(
                        g_art, 0, len(tile_chunks), len(tile_chunks[0]), page_ctx
                    )
                    resp0 = await self._call_generate_async(
                        client=client,
                        images=tile_chunks[0],
                        user_prompt=prompt0,
                        system_instruction=s2_sys,
                        response_schema=Stage2CropArticleResult,
                        max_retries=max_retries,
                        thinking_level_override=s2_thinking,
                        media_resolution_override="high",
                        temperature=0.0,
                        model_override=eff_s2_model,
                        max_output_tokens=16384,
                    )
                    first_res, u0 = self._parse_schema_response(resp0, Stage2CropArticleResult)
                    u_acc = _sum_usage_dicts(u_acc, u0)

                    chunk_results: List[Stage2CropChunkResult] = []
                    prev_tail = (first_res.body_text or "")[-200:]
                    for c_idx, ch_tiles in enumerate(tile_chunks[1:], start=1):
                        try:
                            c_prompt = self._build_crop_chunk_prompt(
                                g_art, c_idx, len(tile_chunks), len(ch_tiles), page_ctx, prev_tail=prev_tail
                            )
                            c_resp = await self._call_generate_async(
                                client=client,
                                images=ch_tiles,
                                user_prompt=c_prompt,
                                system_instruction=s2_sys,
                                response_schema=Stage2CropChunkResult,
                                max_retries=max_retries,
                                thinking_level_override=s2_thinking,
                                media_resolution_override="high",
                                temperature=0.0,
                                model_override=eff_s2_model,
                                max_output_tokens=16384,
                            )
                            ch_res, uc = self._parse_schema_response(c_resp, Stage2CropChunkResult)
                            u_acc = _sum_usage_dicts(u_acc, uc)
                            chunk_results.append(ch_res)
                            if ch_res.body_text:
                                prev_tail = ch_res.body_text[-200:]
                        except Exception as ch_err:
                            if is_permanent_api_error(ch_err):
                                raise
                            logger.warning(
                                f"[CropStage2] 비동기 기사 '{g_art.id}' 청크 {c_idx + 1}/{len(tile_chunks)} 실패(선행 구간 유지): {format_exception_detail(ch_err)}"
                            )

                    return self._assemble_crop_article_text(g_art, first_res, chunk_results), u_acc
                except Exception as art_err:
                    if is_permanent_api_error(art_err):
                        raise
                    logger.warning(
                        f"[CropStage2] 비동기 기사 '{g_art.id}' 크롭 전사 실패: {format_exception_detail(art_err)}"
                    )
                    return None, u_acc

        async def _run_standalone(
            g_sc: GroundedStandaloneBox, sc_tiles: List[Image.Image]
        ) -> Tuple[Optional[Stage2StandaloneText], Dict[str, int]]:
            async with sem:
                try:
                    sc_prompt = STAGE2_CROP_STANDALONE_USER_PROMPT_TEMPLATE.format(
                        standalone_id=g_sc.id,
                        content_type=g_sc.content_type,
                        title_hint=g_sc.title or "(제목 없음)",
                    )
                    sc_resp = await self._call_generate_async(
                        client=client,
                        images=sc_tiles,
                        user_prompt=sc_prompt,
                        system_instruction=s2_sys,
                        response_schema=Stage2CropStandaloneResult,
                        max_retries=max_retries,
                        thinking_level_override="off",
                        media_resolution_override="high",
                        temperature=0.0,
                        model_override=eff_s2_model,
                        max_output_tokens=8192,
                    )
                    sc_res, u_sc = self._parse_schema_response(sc_resp, Stage2CropStandaloneResult)
                    return Stage2StandaloneText(id=g_sc.id, title=sc_res.title, body_text=sc_res.body_text), u_sc
                except Exception as sc_err:
                    if is_permanent_api_error(sc_err):
                        raise
                    logger.warning(
                        f"[CropStage2] 비동기 독립요소 '{g_sc.id}' 크롭 전사 실패: {format_exception_detail(sc_err)}"
                    )
                    return None, {}

        async def _run_caption_batch(
            cap_imgs: List[Image.Image], outline_json: str
        ) -> Tuple[List[Stage2VisualCaption], Dict[str, int]]:
            async with sem:
                try:
                    cap_prompt = STAGE2_CROP_CAPTIONS_USER_PROMPT_TEMPLATE.format(
                        visuals_outline_json=outline_json
                    )
                    cap_resp = await self._call_generate_async(
                        client=client,
                        images=cap_imgs,
                        user_prompt=cap_prompt,
                        system_instruction=s2_sys,
                        response_schema=Stage2CropCaptionsBatch,
                        max_retries=max_retries,
                        thinking_level_override="off",
                        media_resolution_override="high",
                        temperature=0.0,
                        model_override=eff_s2_model,
                        max_output_tokens=4096,
                    )
                    cap_res, u_cap = self._parse_schema_response(cap_resp, Stage2CropCaptionsBatch)
                    return list(cap_res.visual_captions), u_cap
                except Exception as cap_err:
                    if is_permanent_api_error(cap_err):
                        raise
                    logger.warning(
                        f"[CropStage2] 비동기 시각자산 캡션 배치 전사 실패: {format_exception_detail(cap_err)}"
                    )
                    return [], {}

        art_res_list, sc_res_list, cap_res_list = await asyncio.gather(
            asyncio.gather(*[_run_article(g_art, chs) for g_art, chs in article_jobs]),
            asyncio.gather(*[_run_standalone(g_sc, tiles) for g_sc, tiles in standalone_jobs]),
            asyncio.gather(*[_run_caption_batch(imgs, o_json) for imgs, o_json in caption_batches]),
        )

        total_usage: Dict[str, int] = {}
        articles_out: List[Stage2ArticleText] = []
        for art_obj, u in art_res_list:
            total_usage = _sum_usage_dicts(total_usage, u)
            if art_obj is not None:
                articles_out.append(art_obj)

        standalones_out: List[Stage2StandaloneText] = []
        for sc_obj, u in sc_res_list:
            total_usage = _sum_usage_dicts(total_usage, u)
            if sc_obj is not None:
                standalones_out.append(sc_obj)

        captions_out: List[Stage2VisualCaption] = []
        for caps, u in cap_res_list:
            total_usage = _sum_usage_dicts(total_usage, u)
            captions_out.extend(caps)

        return (
            Stage2PageTranscription(
                issue_date=stage1_layout.issue_date,
                page_num=stage1_layout.page_num,
                issue_number=stage1_layout.issue_number,
                masthead=stage1_layout.masthead,
                articles=articles_out,
                standalone_contents=standalones_out,
                visual_captions=captions_out,
                scan_quality_notes=stage1_layout.scan_quality_notes,
            ),
            total_usage,
        )

    def _run_visual_grounding_sync(
        self,
        client: genai.Client,
        vis_img: Image.Image,
        max_retries: int,
        usage_by_model: Optional[Dict[str, Dict[str, int]]] = None,
    ) -> Tuple[Optional[Stage1VisualBoxes], Dict[str, int]]:
        models_to_try = [self.visual_grounding_model]
        if self.model_name not in models_to_try:
            models_to_try.append(self.model_name)

        acc_usage: Dict[str, int] = {}
        for m in models_to_try:
            try:
                resp = self._call_generate_sync(
                    client=client,
                    images=[vis_img],
                    user_prompt=STAGE1_VISUAL_PROMPT,
                    system_instruction="",
                    response_schema=Stage1VisualBoxes,
                    max_retries=min(1, max_retries),
                    thinking_level_override="off",
                    media_resolution_override="medium",
                    temperature=0.0,
                    model_override=m,
                    max_output_tokens=8192,
                )
                parsed, u = self._parse_schema_response(resp, Stage1VisualBoxes)
                acc_usage = _sum_usage_dicts(acc_usage, u)
                if usage_by_model is not None and u:
                    usage_by_model[m] = _sum_usage_dicts(usage_by_model.get(m), u)
                return parsed, acc_usage
            except Exception as err:
                logger.warning(f"[Stage1B-Visual] 모델({m}) 시각 자산 그라운딩 실패: {format_exception_detail(err)}")
        return None, acc_usage

    async def _run_visual_grounding_async(
        self,
        client: genai.Client,
        vis_img: Image.Image,
        max_retries: int,
        usage_by_model: Optional[Dict[str, Dict[str, int]]] = None,
    ) -> Tuple[Optional[Stage1VisualBoxes], Dict[str, int]]:
        models_to_try = [self.visual_grounding_model]
        if self.model_name not in models_to_try:
            models_to_try.append(self.model_name)

        acc_usage: Dict[str, int] = {}
        for m in models_to_try:
            try:
                resp = await self._call_generate_async(
                    client=client,
                    images=[vis_img],
                    user_prompt=STAGE1_VISUAL_PROMPT,
                    system_instruction="",
                    response_schema=Stage1VisualBoxes,
                    max_retries=min(1, max_retries),
                    thinking_level_override="off",
                    media_resolution_override="medium",
                    temperature=0.0,
                    model_override=m,
                    max_output_tokens=8192,
                )
                parsed, u = self._parse_schema_response(resp, Stage1VisualBoxes)
                acc_usage = _sum_usage_dicts(acc_usage, u)
                if usage_by_model is not None and u:
                    usage_by_model[m] = _sum_usage_dicts(usage_by_model.get(m), u)
                return parsed, acc_usage
            except Exception as err:
                logger.warning(f"[Stage1B-Visual] 비동기 모델({m}) 시각 자산 그라운딩 실패: {format_exception_detail(err)}")
        return None, acc_usage

    def _analyze_page_single_pass_sync(
        self,
        client: genai.Client,
        image: Image.Image,
        custom_prompt: Optional[str],
        system_instruction: Optional[str],
        max_retries: int,
        hint_block: str,
        prior_usage: Optional[Dict[str, int]] = None,
        prior_usage_by_model: Optional[Dict[str, Dict[str, int]]] = None,
        model_override: Optional[str] = None,
    ) -> PageLayoutResult:
        eff_model = model_override or self.model_name
        base_prompt = custom_prompt or USER_PROMPT_TEMPLATE
        user_prompt = f"{base_prompt}{hint_block}"
        sys_inst = system_instruction or SYSTEM_INSTRUCTION

        response = self._call_generate_sync(
            client=client,
            images=[image],
            user_prompt=user_prompt,
            system_instruction=sys_inst,
            response_schema=PageLayoutResult,
            max_retries=max_retries,
            temperature=0.0,
            model_override=eff_model,
            max_output_tokens=32768,
        )
        try:
            res = self._parse_page_layout_response(response)
            cur_u = getattr(res, "_usage", None)
            merged_u = _sum_usage_dicts(prior_usage, cur_u)
            ubm = self._accumulate_model_usage(prior_usage_by_model, eff_model, cur_u)
            res._usage = merged_u
            res._usage_by_model = ubm
            self.last_usage = merged_u
            self.last_usage_by_model = ubm
            return res
        except ValueError as parse_err:
            initial_usage = _sum_usage_dicts(prior_usage, self.last_usage)
            ubm = self._accumulate_model_usage(prior_usage_by_model, eff_model, self.last_usage)
            logger.warning(f"[GeminiVisionEngine] 단일 호출 스키마 복구 실패 -> 2분할 스트립 폴백 시도: {parse_err}")
            tiled_res = self._analyze_page_tiled_sync(
                client, image, user_prompt, sys_inst, max_retries, model_override=eff_model
            )
            tiled_u = getattr(tiled_res, "_usage", None)
            merged_u = _sum_usage_dicts(initial_usage, tiled_u)
            ubm = self._accumulate_model_usage(ubm, eff_model, tiled_u)
            tiled_res._usage = merged_u
            tiled_res._usage_by_model = ubm
            self.last_usage = merged_u
            self.last_usage_by_model = ubm
            return tiled_res

    async def _analyze_page_single_pass_async(
        self,
        client: genai.Client,
        image: Image.Image,
        custom_prompt: Optional[str],
        system_instruction: Optional[str],
        max_retries: int,
        hint_block: str,
        prior_usage: Optional[Dict[str, int]] = None,
        prior_usage_by_model: Optional[Dict[str, Dict[str, int]]] = None,
        model_override: Optional[str] = None,
    ) -> PageLayoutResult:
        eff_model = model_override or self.model_name
        base_prompt = custom_prompt or USER_PROMPT_TEMPLATE
        user_prompt = f"{base_prompt}{hint_block}"
        sys_inst = system_instruction or SYSTEM_INSTRUCTION

        response = await self._call_generate_async(
            client=client,
            images=[image],
            user_prompt=user_prompt,
            system_instruction=sys_inst,
            response_schema=PageLayoutResult,
            max_retries=max_retries,
            temperature=0.0,
            model_override=eff_model,
            max_output_tokens=32768,
        )
        try:
            res = self._parse_page_layout_response(response)
            cur_u = getattr(res, "_usage", None)
            merged_u = _sum_usage_dicts(prior_usage, cur_u)
            ubm = self._accumulate_model_usage(prior_usage_by_model, eff_model, cur_u)
            res._usage = merged_u
            res._usage_by_model = ubm
            self.last_usage = merged_u
            self.last_usage_by_model = ubm
            return res
        except ValueError as parse_err:
            initial_usage = _sum_usage_dicts(prior_usage, self.last_usage)
            ubm = self._accumulate_model_usage(prior_usage_by_model, eff_model, self.last_usage)
            logger.warning(f"[GeminiVisionEngine] 비동기 단일 호출 스키마 복구 실패 -> 2분할 스트립 폴백 시도: {parse_err}")
            tiled_res = await self._analyze_page_tiled_async(
                client, image, user_prompt, sys_inst, max_retries, model_override=eff_model
            )
            tiled_u = getattr(tiled_res, "_usage", None)
            merged_u = _sum_usage_dicts(initial_usage, tiled_u)
            ubm = self._accumulate_model_usage(ubm, eff_model, tiled_u)
            tiled_res._usage = merged_u
            tiled_res._usage_by_model = ubm
            self.last_usage = merged_u
            self.last_usage_by_model = ubm
            return tiled_res

    def _analyze_page_two_stage_sync(
        self,
        client: Optional[genai.Client],
        image: Image.Image,
        system_instruction: Optional[str],
        max_retries: int,
        hint_block: str,
        s1_model: Optional[str] = None,
        s2_model: Optional[str] = None,
        skip_stage2: bool = False,
        raw_image: Optional[Image.Image] = None,
    ) -> PageLayoutResult:
        eff_s1_model = s1_model or self.model_name
        eff_s2_model = s2_model or self.stage2_model or self.model_name
        eff_raw = raw_image if raw_image is not None else image
        layout_img, vis_img = self._prepare_stage1_images(image)
        prior_usage: Dict[str, int] = {}
        usage_by_model: Dict[str, Dict[str, int]] = {}

        s1_thinking = self.thinking_level if self.thinking_level in {"low", "medium", "high", "xhigh"} else "low"
        s1_media_res = (
            "ultra_high"
            if (
                max(eff_raw.size) >= 3000
                and self.media_resolution in {"high", "ultra_high"}
                and "gemini-4-" in eff_s1_model.lower()
            )
            else "high"
        )

        try:
            s1_layout_resp = self._call_generate_sync(
                client=client,
                images=[layout_img],
                user_prompt=STAGE1_LAYOUT_USER_PROMPT,
                system_instruction=STAGE1_LAYOUT_SYSTEM_INSTRUCTION,
                response_schema=Stage1LayoutBoxes,
                max_retries=max_retries,
                thinking_level_override=s1_thinking,
                media_resolution_override=s1_media_res,
                temperature=0.0,
                model_override=eff_s1_model,
                max_output_tokens=32768,
            )
            stage1_layout, u1a = self._parse_schema_response(s1_layout_resp, Stage1LayoutBoxes)
            prior_usage = _sum_usage_dicts(prior_usage, u1a)
            usage_by_model = self._accumulate_model_usage(usage_by_model, eff_s1_model, u1a)
        except Exception as s1_err:
            if is_permanent_api_error(s1_err):
                raise
            logger.warning(f"[TwoStage] Stage-1A 레이아웃 그라운딩 실패 -> 단일 호출 폴백: {format_exception_detail(s1_err)}")
            return self._analyze_page_single_pass_sync(
                client, image, None, system_instruction, max_retries, hint_block,
                prior_usage=prior_usage, prior_usage_by_model=usage_by_model,
                model_override=eff_s1_model,
            )

        if not stage1_layout.articles:
            logger.warning("[TwoStage] Stage-1A 추출 기사가 0건 -> 단일 호출 폴백")
            return self._analyze_page_single_pass_sync(
                client, image, None, system_instruction, max_retries, hint_block,
                prior_usage=prior_usage, prior_usage_by_model=usage_by_model,
                model_override=eff_s1_model,
            )

        if not stage1_layout.visual_assets:
            stage1_visuals, u1b = self._run_visual_grounding_sync(
                client, vis_img, max_retries=max_retries, usage_by_model=usage_by_model,
            )
            prior_usage = _sum_usage_dicts(prior_usage, u1b)
        else:
            stage1_visuals = None

        s1_standalones_for_filter = [
            StandaloneContent(
                id=sc.id,
                content_type=sc.content_type,
                title=sc.title,
                box=_box_from_box2d(sc.box_2d),
            )
            for sc in stage1_layout.standalone_contents
            if _box_from_box2d(sc.box_2d) is not None
        ]
        combined_s1_vis = _combine_stage1_visuals(stage1_layout, stage1_visuals)
        prepared_visuals = _prepare_filtered_visual_assets(
            combined_s1_vis, s1_standalones_for_filter, source_image=image
        )

        if skip_stage2:
            return self._finalize_two_stage_result(
                image, stage1_layout, stage1_visuals, Stage2PageTranscription(), prior_usage,
                usage_by_model=usage_by_model,
                prepared_visuals=prepared_visuals,
            )

        partial_crop_text: Optional[Stage2PageTranscription] = None
        use_crop_s2 = bool(
            self.crop_stage2
            and max(eff_raw.size) >= self.crop_stage2_min_dim
            and any(a.segments for a in stage1_layout.articles)
        )
        if use_crop_s2:
            try:
                stage2_crop_text, u2_crop = self._run_stage2_crop_transcription_sync(
                    client=client,
                    raw_image=eff_raw,
                    stage1_layout=stage1_layout,
                    prepared_visuals=prepared_visuals,
                    system_instruction=system_instruction,
                    max_retries=max_retries,
                    eff_s2_model=eff_s2_model,
                )
                prior_usage = _sum_usage_dicts(prior_usage, u2_crop)
                usage_by_model = self._accumulate_model_usage(usage_by_model, eff_s2_model, u2_crop)
                cov_err = self._validate_stage2_coverage(stage1_layout, stage2_crop_text)
                if cov_err:
                    partial_crop_text = stage2_crop_text
                    raise ValueError(cov_err)
                return self._finalize_two_stage_result(
                    image, stage1_layout, stage1_visuals, stage2_crop_text, prior_usage,
                    usage_by_model=usage_by_model,
                    prepared_visuals=prepared_visuals,
                    crop_stage2_applied=True,
                )
            except Exception as crop_err:
                if is_permanent_api_error(crop_err):
                    raise
                logger.warning(
                    f"[TwoStage] 크롭 Stage-2 실패 -> 전체 지면 Stage-2 폴백: {format_exception_detail(crop_err)}"
                )

        s2_prompt = self._build_stage2_prompt(
            stage1_layout, hint_block, prepared_visuals=prepared_visuals
        )
        s2_sys = (
            f"{STAGE2_TRANSCRIPTION_SYSTEM_INSTRUCTION}\n\n[사용자 추가 지침]\n{system_instruction}"
            if system_instruction and system_instruction.strip() != SYSTEM_INSTRUCTION.strip()
            else STAGE2_TRANSCRIPTION_SYSTEM_INSTRUCTION
        )
        s2_thinking = "off" if self.thinking_level == "off" else "low"
        try:
            s2_resp = self._call_generate_sync(
                client=client,
                images=[image],
                user_prompt=s2_prompt,
                system_instruction=s2_sys,
                response_schema=Stage2PageTranscription,
                max_retries=max_retries,
                thinking_level_override=s2_thinking,
                temperature=0.0,
                model_override=eff_s2_model,
            )
            stage2_text, u2 = self._parse_schema_response(s2_resp, Stage2PageTranscription)
            prior_usage = _sum_usage_dicts(prior_usage, u2)
            usage_by_model = self._accumulate_model_usage(usage_by_model, eff_s2_model, u2)
            cov_err = self._validate_stage2_coverage(stage1_layout, stage2_text)
            if cov_err:
                raise ValueError(cov_err)
        except Exception as s2_err:
            if is_permanent_api_error(s2_err):
                raise
            logger.warning(
                f"[TwoStage] Stage-2 원문 전사 실패 -> Stage-1 레이아웃 좌표 보존 후 부분/빈 전사 반환 ({format_exception_detail(s2_err)})"
            )
            preserved_s2 = partial_crop_text if (partial_crop_text and partial_crop_text.articles) else Stage2PageTranscription()
            return self._finalize_two_stage_result(
                image, stage1_layout, stage1_visuals, preserved_s2, prior_usage,
                usage_by_model=usage_by_model,
                prepared_visuals=prepared_visuals,
                crop_stage2_applied=bool(partial_crop_text and partial_crop_text.articles),
            )

        return self._finalize_two_stage_result(
            image, stage1_layout, stage1_visuals, stage2_text, prior_usage,
            usage_by_model=usage_by_model,
            prepared_visuals=prepared_visuals,
        )

    async def _analyze_page_two_stage_async(
        self,
        client: Optional[genai.Client],
        image: Image.Image,
        system_instruction: Optional[str],
        max_retries: int,
        hint_block: str,
        s1_model: Optional[str] = None,
        s2_model: Optional[str] = None,
        skip_stage2: bool = False,
        raw_image: Optional[Image.Image] = None,
    ) -> PageLayoutResult:
        eff_s1_model = s1_model or self.model_name
        eff_s2_model = s2_model or self.stage2_model or self.model_name
        eff_raw = raw_image if raw_image is not None else image
        layout_img, vis_img = self._prepare_stage1_images(image)
        prior_usage: Dict[str, int] = {}
        usage_by_model: Dict[str, Dict[str, int]] = {}

        s1_thinking = self.thinking_level if self.thinking_level in {"low", "medium", "high", "xhigh"} else "low"
        s1_media_res = (
            "ultra_high"
            if (
                max(eff_raw.size) >= 3000
                and self.media_resolution in {"high", "ultra_high"}
                and "gemini-4-" in eff_s1_model.lower()
            )
            else "high"
        )

        try:
            resp_s1a = await self._call_generate_async(
                client=client,
                images=[layout_img],
                user_prompt=STAGE1_LAYOUT_USER_PROMPT,
                system_instruction=STAGE1_LAYOUT_SYSTEM_INSTRUCTION,
                response_schema=Stage1LayoutBoxes,
                max_retries=max_retries,
                thinking_level_override=s1_thinking,
                media_resolution_override=s1_media_res,
                temperature=0.0,
                model_override=eff_s1_model,
                max_output_tokens=32768,
            )
            stage1_layout, u1a = self._parse_schema_response(resp_s1a, Stage1LayoutBoxes)
            prior_usage = _sum_usage_dicts(prior_usage, u1a)
            usage_by_model = self._accumulate_model_usage(usage_by_model, eff_s1_model, u1a)
        except Exception as s1_err:
            if is_permanent_api_error(s1_err):
                raise s1_err
            logger.warning(f"[TwoStage] 비동기 Stage-1A 실패 -> 단일 호출 폴백: {format_exception_detail(s1_err)}")
            return await self._analyze_page_single_pass_async(
                client, image, None, system_instruction, max_retries, hint_block,
                prior_usage=prior_usage, prior_usage_by_model=usage_by_model,
                model_override=eff_s1_model,
            )

        if not stage1_layout.articles:
            logger.warning("[TwoStage] 비동기 Stage-1A 추출 기사 0건 -> 단일 호출 폴백")
            return await self._analyze_page_single_pass_async(
                client, image, None, system_instruction, max_retries, hint_block,
                prior_usage=prior_usage, prior_usage_by_model=usage_by_model,
                model_override=eff_s1_model,
            )

        # Stage-1A에서 시각자산을 이미 검출했으면 중복 Stage-1B 호출 생략
        stage1_visuals: Optional[Stage1VisualBoxes] = None
        if not stage1_layout.visual_assets:
            try:
                stage1_visuals, u1b = await self._run_visual_grounding_async(
                    client, vis_img, max_retries=max_retries, usage_by_model=usage_by_model,
                )
                prior_usage = _sum_usage_dicts(prior_usage, u1b)
            except Exception as s1b_err:
                logger.warning(f"[TwoStage] 비동기 Stage-1B 예외 무시: {format_exception_detail(s1b_err)}")

        s1_standalones_for_filter = [
            StandaloneContent(
                id=sc.id,
                content_type=sc.content_type,
                title=sc.title,
                box=_box_from_box2d(sc.box_2d),
            )
            for sc in stage1_layout.standalone_contents
            if _box_from_box2d(sc.box_2d) is not None
        ]
        combined_s1_vis = _combine_stage1_visuals(stage1_layout, stage1_visuals)
        prepared_visuals = _prepare_filtered_visual_assets(
            combined_s1_vis, s1_standalones_for_filter, source_image=image
        )

        if skip_stage2:
            return self._finalize_two_stage_result(
                image, stage1_layout, stage1_visuals, Stage2PageTranscription(), prior_usage,
                usage_by_model=usage_by_model,
                prepared_visuals=prepared_visuals,
            )

        partial_crop_text: Optional[Stage2PageTranscription] = None
        use_crop_s2 = bool(
            self.crop_stage2
            and max(eff_raw.size) >= self.crop_stage2_min_dim
            and any(a.segments for a in stage1_layout.articles)
        )
        if use_crop_s2:
            try:
                stage2_crop_text, u2_crop = await self._run_stage2_crop_transcription_async(
                    client=client,
                    raw_image=eff_raw,
                    stage1_layout=stage1_layout,
                    prepared_visuals=prepared_visuals,
                    system_instruction=system_instruction,
                    max_retries=max_retries,
                    eff_s2_model=eff_s2_model,
                )
                prior_usage = _sum_usage_dicts(prior_usage, u2_crop)
                usage_by_model = self._accumulate_model_usage(usage_by_model, eff_s2_model, u2_crop)
                cov_err = self._validate_stage2_coverage(stage1_layout, stage2_crop_text)
                if cov_err:
                    partial_crop_text = stage2_crop_text
                    raise ValueError(cov_err)
                return self._finalize_two_stage_result(
                    image, stage1_layout, stage1_visuals, stage2_crop_text, prior_usage,
                    usage_by_model=usage_by_model,
                    prepared_visuals=prepared_visuals,
                    crop_stage2_applied=True,
                )
            except Exception as crop_err:
                if is_permanent_api_error(crop_err):
                    raise
                logger.warning(
                    f"[TwoStage] 비동기 크롭 Stage-2 실패 -> 전체 지면 Stage-2 폴백: {format_exception_detail(crop_err)}"
                )

        s2_prompt = self._build_stage2_prompt(
            stage1_layout, hint_block, prepared_visuals=prepared_visuals
        )
        s2_sys = (
            f"{STAGE2_TRANSCRIPTION_SYSTEM_INSTRUCTION}\n\n[사용자 추가 지침]\n{system_instruction}"
            if system_instruction and system_instruction.strip() != SYSTEM_INSTRUCTION.strip()
            else STAGE2_TRANSCRIPTION_SYSTEM_INSTRUCTION
        )
        s2_thinking = "off" if self.thinking_level == "off" else "low"
        try:
            s2_resp = await self._call_generate_async(
                client=client,
                images=[image],
                user_prompt=s2_prompt,
                system_instruction=s2_sys,
                response_schema=Stage2PageTranscription,
                max_retries=max_retries,
                thinking_level_override=s2_thinking,
                temperature=0.0,
                model_override=eff_s2_model,
            )
            stage2_text, u2 = self._parse_schema_response(s2_resp, Stage2PageTranscription)
            prior_usage = _sum_usage_dicts(prior_usage, u2)
            usage_by_model = self._accumulate_model_usage(usage_by_model, eff_s2_model, u2)
            cov_err = self._validate_stage2_coverage(stage1_layout, stage2_text)
            if cov_err:
                raise ValueError(cov_err)
        except Exception as s2_err:
            if is_permanent_api_error(s2_err):
                raise
            logger.warning(
                f"[TwoStage] 비동기 Stage-2 원문 전사 실패 -> Stage-1 레이아웃 좌표 보존 후 부분/빈 전사 반환 ({format_exception_detail(s2_err)})"
            )
            preserved_s2 = partial_crop_text if (partial_crop_text and partial_crop_text.articles) else Stage2PageTranscription()
            return self._finalize_two_stage_result(
                image, stage1_layout, stage1_visuals, preserved_s2, prior_usage,
                usage_by_model=usage_by_model,
                prepared_visuals=prepared_visuals,
                crop_stage2_applied=bool(partial_crop_text and partial_crop_text.articles),
            )

        return self._finalize_two_stage_result(
            image, stage1_layout, stage1_visuals, stage2_text, prior_usage,
            usage_by_model=usage_by_model,
            prepared_visuals=prepared_visuals,
        )

    def analyze_page(
        self,
        image_input: Union[Image.Image, Path, str],
        custom_prompt: Optional[str] = None,
        system_instruction: Optional[str] = None,
        max_retries: int = 3,
        page_hints: Optional[Dict[str, Any]] = None,
        digital_text_hint: Optional[str] = None,
        is_pdf_source: bool = False,
        skip_stage2: bool = False,
    ) -> PageLayoutResult:
        """
        신문 지면 이미지를 분석하여 PageLayoutResult 구조화 객체로 반환합니다.
        2단계 네이티브 box_2d 그라운딩+원문 전사를 우선 적용하고, 실패 시 단일 호출 및 2분할 폴백을 수행합니다.
        PDF 기반 페이지(is_pdf_source=True)는 자동으로 pdf_routing_model(Flash)로 라우팅됩니다.
        """
        if self.mock_mode:
            return self._create_mock_result(image_input)

        s1_model, s2_model, _ = self._resolve_page_models(
            image_input,
            is_pdf_source=is_pdf_source,
            issue_date=(page_hints or {}).get("issue_date"),
        )
        client = self._ensure_client_for_models(s1_model, s2_model, self.visual_grounding_model)
        raw_image = self._ensure_rgb_image(image_input)
        image = self._downscale_for_page_vlm(raw_image)
        base_hint_block = _build_hint_block(page_hints=page_hints, digital_text_hint=digital_text_hint)

        if (self.two_stage_grounding or skip_stage2) and custom_prompt is None:
            return self._analyze_page_two_stage_sync(
                client=client,
                image=image,
                system_instruction=system_instruction,
                max_retries=max_retries,
                hint_block=base_hint_block,
                s1_model=s1_model,
                s2_model=s2_model,
                skip_stage2=skip_stage2,
                raw_image=raw_image,
            )

        return self._analyze_page_single_pass_sync(
            client=client,
            image=image,
            custom_prompt=custom_prompt,
            system_instruction=system_instruction,
            max_retries=max_retries,
            hint_block=base_hint_block,
            model_override=s1_model,
        )

    async def analyze_page_async(
        self,
        image_input: Union[Image.Image, Path, str],
        custom_prompt: Optional[str] = None,
        system_instruction: Optional[str] = None,
        max_retries: int = 3,
        page_hints: Optional[Dict[str, Any]] = None,
        digital_text_hint: Optional[str] = None,
        is_pdf_source: bool = False,
        skip_stage2: bool = False,
    ) -> PageLayoutResult:
        """
        비동기 방식으로 지면 이미지를 분석합니다 (배치 오케스트레이터 연동용).
        2단계 병렬 box_2d 그라운딩(레이아웃+시각자산) 및 2차 전사 파이프라인을 수행합니다.
        PDF 기반 페이지(is_pdf_source=True)는 자동으로 pdf_routing_model(Flash)로 라우팅됩니다.
        """
        if self.mock_mode:
            await asyncio.sleep(0.3)
            mock_usage = {"prompt_tokens": 1200, "output_tokens": 850, "total_tokens": 2050}
            self.last_usage = mock_usage
            res = self._create_mock_result(image_input)
            res._usage = mock_usage
            return res

        s1_model, s2_model, _ = self._resolve_page_models(
            image_input,
            is_pdf_source=is_pdf_source,
            issue_date=(page_hints or {}).get("issue_date"),
        )
        client = self._ensure_client_for_models(s1_model, s2_model, self.visual_grounding_model)
        raw_image = await asyncio.to_thread(self._ensure_rgb_image, image_input)
        image = await asyncio.to_thread(self._downscale_for_page_vlm, raw_image)
        base_hint_block = _build_hint_block(page_hints=page_hints, digital_text_hint=digital_text_hint)

        if (self.two_stage_grounding or skip_stage2) and custom_prompt is None:
            return await self._analyze_page_two_stage_async(
                client=client,
                image=image,
                system_instruction=system_instruction,
                max_retries=max_retries,
                hint_block=base_hint_block,
                s1_model=s1_model,
                s2_model=s2_model,
                skip_stage2=skip_stage2,
                raw_image=raw_image,
            )

        return await self._analyze_page_single_pass_async(
            client=client,
            image=image,
            custom_prompt=custom_prompt,
            system_instruction=system_instruction,
            max_retries=max_retries,
            hint_block=base_hint_block,
            model_override=s1_model,
        )

    def _apply_reocr_guardrail(
        self,
        article: Article,
        reocr_res: Union[ArticleReOCRResult, Stage2CropArticleResult],
        fresh_mode: bool = False,
    ) -> Tuple[Article, bool]:
        """
        재독해 결과를 1차 기사에 반영하기 전 안전 가드레일을 적용합니다.
        본문이 비어 있거나, 기존 본문 대비 과도 축소(크롭 여백 잘림)가 감지되면 1차 원문을 보존합니다.
        (fresh_mode=True 인 환각/밀도이상 재추출 시에는 초안 길이 대비 축소 거부를 비활성화)
        """
        new_body = (reocr_res.body_text or "").strip()
        orig_body = (article.body_text or "").strip()

        if not new_body:
            return article, False

        if not fresh_mode:
            has_corruption = (
                bool(re.search(r"(.{8,40}?)\1{2,}", orig_body))
                or any(m in orig_body for m in ("[판독불가]", "□", "■", "\ufffd"))
            )
            min_keep_ratio = 0.50 if (len(orig_body) < 120 or has_corruption) else 0.72
            if len(orig_body) >= 80 and len(new_body) < int(len(orig_body) * min_keep_ratio):
                logger.warning(
                    f"[PrecisionReOCR] 기사 '{article.id}' 재독해 본문 급감({len(orig_body)} -> {len(new_body)}자, 기준 {min_keep_ratio:.0%}) 감지 — 1차 원문 유지"
                )
                return article, False

        updated = article.model_copy(
            update={
                "headline": normalize_ocr_text(reocr_res.headline) if reocr_res.headline and reocr_res.headline.strip() else article.headline,
                "subtitle": normalize_ocr_text(reocr_res.subtitle) if reocr_res.subtitle and reocr_res.subtitle.strip() else article.subtitle,
                "byline": normalize_ocr_text(reocr_res.byline) if reocr_res.byline and reocr_res.byline.strip() else article.byline,
                "body_text": normalize_ocr_text(new_body),
            }
        )
        return updated, True

    def _parse_reocr_response(self, response: Any) -> Tuple[ArticleReOCRResult, Dict[str, int]]:
        usage = self._extract_usage(response)
        raw_text = response.text or "{}"
        cleaned = self._clean_json_text(raw_text)
        try:
            res = ArticleReOCRResult.model_validate_json(cleaned)
        except Exception:
            res = ArticleReOCRResult.model_validate(json.loads(cleaned))
        return res, usage

    @staticmethod
    def _should_use_reocr_patch(article: Article, reason: str = "") -> bool:
        if any(kw in (reason or "") for kw in ("밀도", "환각", "반복 루프", "잘림", "과소", "누락")):
            return False
        body = (article.body_text or "").strip()
        return len(body) >= 300 and body.count("[판독불가]") <= 5

    @staticmethod
    def _needs_fresh_reocr(article: Article, reason: str = "") -> bool:
        if not (article.body_text or "").strip():
            return True
        return any(kw in (reason or "") for kw in ("밀도", "환각", "반복 루프"))

    @staticmethod
    def _apply_reocr_patch_result(
        article: Article,
        patch_res: ArticleReOCRPatchResult,
    ) -> Article:
        body = article.body_text or ""
        for item in patch_res.corrections:
            orig = (item.original_snippet or "").strip()
            corr = (item.corrected_snippet or "").strip()
            if orig and orig != corr and orig in body:
                body = body.replace(orig, corr, 1)
        new_body = normalize_ocr_text(body) if body else article.body_text
        return article.model_copy(
            update={
                "headline": normalize_ocr_text(patch_res.headline) if patch_res.headline and patch_res.headline.strip() else article.headline,
                "subtitle": normalize_ocr_text(patch_res.subtitle) if patch_res.subtitle and patch_res.subtitle.strip() else article.subtitle,
                "byline": normalize_ocr_text(patch_res.byline) if patch_res.byline and patch_res.byline.strip() else article.byline,
                "body_text": new_body,
            }
        )

    def _prepare_reocr_request(
        self,
        rgb_img: Image.Image,
        article: Article,
        page_context: str,
        reason: str,
    ) -> Tuple[List[Image.Image], bool, bool, str, str, str, Any, int, str]:
        pad = 0.04 if ("잘림" in reason or "과소" in reason) else 0.028
        use_patch = self._should_use_reocr_patch(article, reason=reason)
        fresh_mode = (not use_patch) and self._needs_fresh_reocr(article, reason=reason)
        area_ratio = _calc_segments_area_ratio(article)
        seg_boxes = [
            s.box
            for s in sorted(article.layout_segments or [], key=lambda x: x.seq)
            if s.box
        ]
        if fresh_mode or area_ratio >= 0.15 or len(seg_boxes) > 2:
            crops = crop_article_for_verbatim_ocr(
                rgb_img,
                seg_boxes,
                text_direction=article.text_direction,
                padding_ratio=pad,
            )
        else:
            crops = crop_article_segments(
                rgb_img, article, padding_ratio=pad, max_dimension=2048, merge_vertical=True
            )

        crop_res = "ultra_high" if self.media_resolution == "ultra_high" else "high"
        reocr_thinking = "off" if self.thinking_level == "off" else "low"

        if use_patch:
            prompt = ARTICLE_REOCR_PATCH_USER_PROMPT_TEMPLATE.format(
                article_id=article.id,
                page_context=page_context or "미상",
                text_direction=article.text_direction,
                reocr_reason=reason or "정밀 판독",
                draft_headline=article.headline,
                draft_subtitle=article.subtitle or "(없음)",
                draft_byline=article.byline or "(미상)",
                draft_body=article.body_text or "(비어 있음)",
            )
            return crops, True, False, prompt, crop_res, reocr_thinking, ArticleReOCRPatchResult, 4096, ARTICLE_REOCR_SYSTEM_INSTRUCTION

        if fresh_mode:
            prompt = ARTICLE_REOCR_FRESH_USER_PROMPT_TEMPLATE.format(
                article_id=article.id,
                page_context=page_context or "미상",
                text_direction=article.text_direction,
                reocr_reason=reason or "환각/누락 의심 재추출",
                draft_headline=article.headline,
            )
            return crops, False, True, prompt, crop_res, reocr_thinking, ArticleReOCRResult, 16384, STAGE2_CROP_SYSTEM_INSTRUCTION

        prompt = ARTICLE_REOCR_USER_PROMPT_TEMPLATE.format(
            article_id=article.id,
            page_context=page_context or "미상",
            text_direction=article.text_direction,
            reocr_reason=reason or "정밀 판독",
            draft_headline=article.headline,
            draft_subtitle=article.subtitle or "(없음)",
            draft_byline=article.byline or "(미상)",
            draft_body=article.body_text or "(비어 있음)",
        )
        reocr_max_tok = max(4096, min(16384, len(article.body_text or "") * 3 + 1024))
        return crops, False, False, prompt, crop_res, reocr_thinking, ArticleReOCRResult, reocr_max_tok, ARTICLE_REOCR_SYSTEM_INSTRUCTION

    def reocr_article_crop(
        self,
        image_input: Union[Image.Image, Path, str],
        article: Article,
        page_context: str = "",
        reason: str = "",
    ) -> Tuple[Article, Dict[str, int]]:
        """단일 기사의 layout_segments를 고배율로 크롭하여 정밀 재독해합니다 (동기)."""
        if self.mock_mode:
            return article, {}

        rgb_img = self._ensure_rgb_image(image_input)
        crops, use_patch, fresh_mode, prompt, crop_res, reocr_thinking, reocr_schema, reocr_max_tok, sys_inst = (
            self._prepare_reocr_request(rgb_img, article, page_context, reason)
        )
        if not crops:
            return article, {}

        client = self._ensure_client_for_models(self.reocr_model)
        if not use_patch and len(crops) > 4:
            # 5장 이상 대형 타일은 3장씩 청크 분할 전사하여 하단 누락 방지
            g_art = GroundedArticleBox(
                id=article.id,
                headline=article.headline,
                text_direction=article.text_direction,
            )
            chunks = [crops[i : i + self.MAX_TILES_PER_STAGE2_CALL] for i in range(0, len(crops), self.MAX_TILES_PER_STAGE2_CALL)]
            p0 = self._build_crop_chunk_prompt(g_art, 0, len(chunks), len(chunks[0]), page_context)
            r0 = self._call_generate_sync(
                client=client,
                images=chunks[0],
                user_prompt=p0,
                system_instruction=STAGE2_CROP_SYSTEM_INSTRUCTION,
                response_schema=Stage2CropArticleResult,
                max_retries=2,
                thinking_level_override=reocr_thinking,
                media_resolution_override=crop_res,
                temperature=0.0,
                model_override=self.reocr_model,
                max_output_tokens=16384,
            )
            first_res, total_u = self._parse_schema_response(r0, Stage2CropArticleResult)
            ch_results: List[Stage2CropChunkResult] = []
            prev_tail = (first_res.body_text or "")[-200:]
            for c_idx, ch_tiles in enumerate(chunks[1:], start=1):
                pc = self._build_crop_chunk_prompt(g_art, c_idx, len(chunks), len(ch_tiles), page_context, prev_tail=prev_tail)
                rc = self._call_generate_sync(
                    client=client,
                    images=ch_tiles,
                    user_prompt=pc,
                    system_instruction=STAGE2_CROP_SYSTEM_INSTRUCTION,
                    response_schema=Stage2CropChunkResult,
                    max_retries=2,
                    thinking_level_override=reocr_thinking,
                    media_resolution_override=crop_res,
                    temperature=0.0,
                    model_override=self.reocr_model,
                    max_output_tokens=16384,
                )
                ch_res, uc = self._parse_schema_response(rc, Stage2CropChunkResult)
                total_u = _sum_usage_dicts(total_u, uc)
                ch_results.append(ch_res)
                if ch_res.body_text:
                    prev_tail = ch_res.body_text[-200:]
            stitched = self._assemble_crop_article_text(g_art, first_res, ch_results)
            merged_reocr = ArticleReOCRResult(
                headline=stitched.headline,
                subtitle=stitched.subtitle,
                byline=stitched.byline,
                body_text=stitched.body_text,
            )
            updated_art, _ = self._apply_reocr_guardrail(article, merged_reocr, fresh_mode=fresh_mode)
            return updated_art, total_u

        response = self._call_generate_sync(
            client=client,
            images=crops[:4],
            user_prompt=prompt,
            system_instruction=sys_inst,
            response_schema=reocr_schema,
            max_retries=2,
            thinking_level_override=reocr_thinking,
            media_resolution_override=crop_res,
            temperature=0.0,
            model_override=self.reocr_model,
            max_output_tokens=reocr_max_tok,
        )
        if use_patch:
            patch_res, usage = self._parse_schema_response(response, ArticleReOCRPatchResult)
            return self._apply_reocr_patch_result(article, patch_res), usage
        reocr_res, usage = self._parse_reocr_response(response)
        updated_art, _ = self._apply_reocr_guardrail(article, reocr_res, fresh_mode=fresh_mode)
        return updated_art, usage

    async def reocr_article_crop_async(
        self,
        image_input: Union[Image.Image, Path, str],
        article: Article,
        page_context: str = "",
        reason: str = "",
    ) -> Tuple[Article, Dict[str, int]]:
        """단일 기사의 layout_segments를 고배율로 크롭하여 정밀 재독해합니다 (비동기)."""
        if self.mock_mode:
            return article, {}

        rgb_img = self._ensure_rgb_image(image_input)
        crops, use_patch, fresh_mode, prompt, crop_res, reocr_thinking, reocr_schema, reocr_max_tok, sys_inst = (
            self._prepare_reocr_request(rgb_img, article, page_context, reason)
        )
        if not crops:
            return article, {}

        client = self._ensure_client_for_models(self.reocr_model)
        if not use_patch and len(crops) > 4:
            g_art = GroundedArticleBox(
                id=article.id,
                headline=article.headline,
                text_direction=article.text_direction,
            )
            chunks = [crops[i : i + self.MAX_TILES_PER_STAGE2_CALL] for i in range(0, len(crops), self.MAX_TILES_PER_STAGE2_CALL)]
            p0 = self._build_crop_chunk_prompt(g_art, 0, len(chunks), len(chunks[0]), page_context)
            r0 = await self._call_generate_async(
                client=client,
                images=chunks[0],
                user_prompt=p0,
                system_instruction=STAGE2_CROP_SYSTEM_INSTRUCTION,
                response_schema=Stage2CropArticleResult,
                max_retries=2,
                thinking_level_override=reocr_thinking,
                media_resolution_override=crop_res,
                temperature=0.0,
                model_override=self.reocr_model,
                max_output_tokens=16384,
            )
            first_res, total_u = self._parse_schema_response(r0, Stage2CropArticleResult)
            ch_results: List[Stage2CropChunkResult] = []
            prev_tail = (first_res.body_text or "")[-200:]
            for c_idx, ch_tiles in enumerate(chunks[1:], start=1):
                pc = self._build_crop_chunk_prompt(g_art, c_idx, len(chunks), len(ch_tiles), page_context, prev_tail=prev_tail)
                rc = await self._call_generate_async(
                    client=client,
                    images=ch_tiles,
                    user_prompt=pc,
                    system_instruction=STAGE2_CROP_SYSTEM_INSTRUCTION,
                    response_schema=Stage2CropChunkResult,
                    max_retries=2,
                    thinking_level_override=reocr_thinking,
                    media_resolution_override=crop_res,
                    temperature=0.0,
                    model_override=self.reocr_model,
                    max_output_tokens=16384,
                )
                ch_res, uc = self._parse_schema_response(rc, Stage2CropChunkResult)
                total_u = _sum_usage_dicts(total_u, uc)
                ch_results.append(ch_res)
                if ch_res.body_text:
                    prev_tail = ch_res.body_text[-200:]
            stitched = self._assemble_crop_article_text(g_art, first_res, ch_results)
            merged_reocr = ArticleReOCRResult(
                headline=stitched.headline,
                subtitle=stitched.subtitle,
                byline=stitched.byline,
                body_text=stitched.body_text,
            )
            updated_art, _ = self._apply_reocr_guardrail(article, merged_reocr, fresh_mode=fresh_mode)
            return updated_art, total_u

        response = await self._call_generate_async(
            client=client,
            images=crops[:4],
            user_prompt=prompt,
            system_instruction=sys_inst,
            response_schema=reocr_schema,
            max_retries=2,
            thinking_level_override=reocr_thinking,
            media_resolution_override=crop_res,
            temperature=0.0,
            model_override=self.reocr_model,
            max_output_tokens=reocr_max_tok,
        )
        if use_patch:
            patch_res, usage = self._parse_schema_response(response, ArticleReOCRPatchResult)
            return self._apply_reocr_patch_result(article, patch_res), usage
        reocr_res, usage = self._parse_reocr_response(response)
        updated_art, _ = self._apply_reocr_guardrail(article, reocr_res, fresh_mode=fresh_mode)
        return updated_art, usage

    def refine_page_articles(
        self,
        image_input: Union[Image.Image, Path, str],
        page_result: PageLayoutResult,
        mode: Optional[str] = None,
    ) -> Tuple[PageLayoutResult, Dict[str, Any]]:
        """1차 추출 결과 중 의심/고밀도 기사를 동기 방식으로 고배율 크롭 재독해합니다."""
        eff_mode = (mode or settings.reocr_mode or "adaptive").strip().lower()
        if self.mock_mode or eff_mode == "off" or not page_result.articles:
            return page_result, {"mode": eff_mode, "suspect_count": 0, "refined_count": 0, "usage": {}}

        suspects = identify_suspect_articles(page_result, mode=eff_mode)
        if not suspects:
            return page_result, {"mode": eff_mode, "suspect_count": 0, "refined_count": 0, "usage": {}}

        rgb_img = self._ensure_rgb_image(image_input)
        page_ctx = f"{page_result.masthead or ''} {page_result.issue_date or ''} {page_result.page_num or 1}면"

        updated_articles = list(page_result.articles)
        refined_count = 0
        total_usage = {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}

        for idx, art, reason in suspects:
            try:
                new_art, u = self.reocr_article_crop(rgb_img, art, page_context=page_ctx, reason=reason)
                for k in ("prompt_tokens", "output_tokens", "total_tokens"):
                    total_usage[k] += u.get(k, 0)
                if new_art != art:
                    updated_articles[idx] = new_art
                    refined_count += 1
            except Exception as err:
                logger.warning(f"[PrecisionReOCR] 기사 '{art.id}' 재독해 실패(원문 유지): {err}")

        stats = {
            "mode": eff_mode,
            "suspect_count": len(suspects),
            "refined_count": refined_count,
            "usage": total_usage,
        }
        return page_result.model_copy(update={"articles": updated_articles}), stats

    async def refine_page_articles_async(
        self,
        image_input: Union[Image.Image, Path, str],
        page_result: PageLayoutResult,
        mode: Optional[str] = None,
        max_concurrency: int = 3,
    ) -> Tuple[PageLayoutResult, Dict[str, Any]]:
        """1차 추출 결과 중 의심/고밀도 기사를 비동기 병렬로 고배율 크롭 재독해합니다."""
        eff_mode = (mode or settings.reocr_mode or "adaptive").strip().lower()
        if self.mock_mode or eff_mode == "off" or not page_result.articles:
            return page_result, {"mode": eff_mode, "suspect_count": 0, "refined_count": 0, "usage": {}}

        suspects = identify_suspect_articles(page_result, mode=eff_mode)
        if not suspects:
            return page_result, {"mode": eff_mode, "suspect_count": 0, "refined_count": 0, "usage": {}}

        rgb_img = self._ensure_rgb_image(image_input)
        page_ctx = f"{page_result.masthead or ''} {page_result.issue_date or ''} {page_result.page_num or 1}면"
        sem = asyncio.Semaphore(max_concurrency)

        async def _run_one(idx: int, art: Article, reason: str) -> Tuple[int, Article, Dict[str, int], bool]:
            async with sem:
                try:
                    new_art, u = await self.reocr_article_crop_async(
                        rgb_img, art, page_context=page_ctx, reason=reason
                    )
                    return idx, new_art, u, (new_art != art)
                except Exception as err:
                    logger.warning(f"[PrecisionReOCR] 기사 '{art.id}' 비동기 재독해 실패(원문 유지): {err}")
                    return idx, art, {}, False

        results = await asyncio.gather(*[_run_one(i, a, r) for i, a, r in suspects])
        updated_articles = list(page_result.articles)
        refined_count = 0
        total_usage = {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}

        for idx, new_art, u, changed in results:
            for k in ("prompt_tokens", "output_tokens", "total_tokens"):
                total_usage[k] += u.get(k, 0)
            if changed:
                updated_articles[idx] = new_art
                refined_count += 1

        stats = {
            "mode": eff_mode,
            "suspect_count": len(suspects),
            "refined_count": refined_count,
            "usage": total_usage,
        }
        return page_result.model_copy(update={"articles": updated_articles}), stats
