"""V2 Stage 1-A: PP-DocLayoutV4 레이아웃 검출, OpenCV/NumPy 괘선 검출 및 VLM 시각자산 정밀 보정.

1950년대~2000년대 한국 대학신문 스캔본에서:
1. PP-DocLayoutV4(또는 OpenCV/NumPy 폴백)로 초기 블록(제목, 본문, 사진, 캡션, 헤더/푸터)과 폴리곤을 검출합니다.
2. Class-aware NMS로 동종 클래스 중복/내포 박스를 제거합니다.
3. 수평/수직 괘선 및 테두리 박스(enclosed_boxes)를 검출해 블록 경계를 괘선에 스냅합니다.
4. 흑백 반전 텍스트 배너('대학 교육 목표 설정', '國立安東大에 바란다' 등)를 픽셀 휴리스틱으로 탐지해
   VLM(Qwen4-35B-A3B / Qwen3.8-27B) Step 1-A Part 2로 재분류·타이트 크롭 검증을 수행합니다.
"""

from __future__ import annotations

import json
import logging
import math
import re
from typing import Any, Dict, List, Literal, Optional, Tuple, Type, TypeVar

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field, field_validator

from gp_newspaper_ocr.models.schemas import Box, Point
from gp_newspaper_ocr.v2.config_v2 import PADDLE_LAYOUT_MODEL, QWEN4_MOE_FP8

try:
    from gp_newspaper_ocr.extractor.image_utils import (
        calculate_box_iou,
        denormalize_box,
        trim_visual_asset_borders,
    )
except ImportError:  # pragma: no cover - minimal CV venv without python-dotenv
    def calculate_box_iou(box1: Box, box2: Box) -> float:
        inter_ymin = max(box1.ymin, box2.ymin)
        inter_xmin = max(box1.xmin, box2.xmin)
        inter_ymax = min(box1.ymax, box2.ymax)
        inter_xmax = min(box1.xmax, box2.xmax)
        inter_area = max(0.0, inter_xmax - inter_xmin) * max(0.0, inter_ymax - inter_ymin)
        area1 = max(0.0, box1.xmax - box1.xmin) * max(0.0, box1.ymax - box1.ymin)
        area2 = max(0.0, box2.xmax - box2.xmin) * max(0.0, box2.ymax - box2.ymin)
        union_area = area1 + area2 - inter_area
        return (inter_area / union_area) if union_area > 0.0 else 0.0

    def denormalize_box(
        box: Box,
        img_width: int,
        img_height: int,
        padding_ratio: float = 0.0,
    ) -> Tuple[int, int, int, int]:
        ymin, ymax = min(box.ymin, box.ymax), max(box.ymin, box.ymax)
        xmin, xmax = min(box.xmin, box.xmax), max(box.xmin, box.xmax)
        left = (xmin / 1000.0) * img_width
        top = (ymin / 1000.0) * img_height
        right = (xmax / 1000.0) * img_width
        bottom = (ymax / 1000.0) * img_height
        if padding_ratio > 0.0:
            pad_x = (right - left) * padding_ratio
            pad_y = (bottom - top) * padding_ratio
            left -= pad_x
            right += pad_x
            top -= pad_y
            bottom += pad_y
        left_px = max(0, min(int(round(left)), img_width - 1))
        top_px = max(0, min(int(round(top)), img_height - 1))
        right_px = max(left_px + 1, min(int(round(right)), img_width))
        bottom_px = max(top_px + 1, min(int(round(bottom)), img_height))
        return left_px, top_px, right_px, bottom_px

    def trim_visual_asset_borders(img: Image.Image) -> Image.Image:
        return img

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - main .venv does not require cv2
    cv2 = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_T = TypeVar("_T", bound=BaseModel)
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", flags=re.IGNORECASE)

VISUAL_CANDIDATE_LABELS = frozenset({"image", "figure", "picture", "chart", "seal", "photo", "cartoon", "illustration"})


# ---------------------------------------------------------------------------
# Pydantic 데이터 모델 (모두 0~1000 정규화 좌표계 사용)
# ---------------------------------------------------------------------------


class DetectedLayoutBlock(BaseModel):
    """Stage 1-A 레이아웃 검출 단일 블록 (0~1000 정규화 좌표)."""

    block_id: str = Field(..., description="블록 고유 ID (예: 'blk_001')")
    label: str = Field(..., description="레이아웃 클래스 라벨 (예: 'text', 'doc_title', 'image')")
    score: float = Field(1.0, description="검출 신뢰도 (0.0 ~ 1.0)")
    box: Box = Field(..., description="정규화 경계 상자 [ymin, xmin, ymax, xmax] (0~1000)")
    polygon: Optional[List[Point]] = Field(None, description="다각형 윤곽 좌표 목록 (0~1000)")
    reading_order: int = Field(0, description="검출기 추정 읽기 순서")
    suspected_banner: bool = Field(False, description="흑백 반전 텍스트 배너 오탐 의심 플래그")
    caption_hint: Optional[str] = Field(None, description="인접 또는 VLM 추출 캡션 힌트")
    asset_type_hint: Optional[str] = Field(None, description="VLM 검증된 시각 자산 유형 힌트")
    description_ko: Optional[str] = Field(None, description="VLM 생성 간결 한국어 설명")


class RuleLinesResult(BaseModel):
    """신문 지면의 수평/수직 괘선 및 폐쇄 테두리 박스 검출 결과 (0~1000 정규화)."""

    horizontal_lines: List[Tuple[float, float, float, float]] = Field(
        default_factory=list,
        description="수평 괘선 목록 [(ymin, xmin, ymax, xmax), ...]",
    )
    vertical_lines: List[Tuple[float, float, float, float]] = Field(
        default_factory=list,
        description="수직 괘선 목록 [(ymin, xmin, ymax, xmax), ...]",
    )
    enclosed_boxes: List[Box] = Field(
        default_factory=list,
        description="괘선으로 둘러싸인 박스형 광고/공고 영역",
    )


class V2Stage1AResult(BaseModel):
    """Stage 1-A 통합 산출물."""

    blocks: List[DetectedLayoutBlock] = Field(default_factory=list)
    rule_lines: RuleLinesResult = Field(default_factory=RuleLinesResult)
    image_size: Tuple[int, int] = Field(..., description="입력 이미지 원본 크기 (width, height)")


class V2VisualRefinementItem(BaseModel):
    """VLM Step 1-A Part 2 개별 시각 후보 검증 결과."""

    block_id: str = Field(..., description="대상 블록 ID")
    is_text_banner: bool = Field(False, description="사진이 아니라 흑백 반전/음영 제목 배너인지 여부")
    asset_type: Literal["photo", "cartoon", "illustration", "chart", "other"] = Field(
        "photo", description="시각 자산 세부 유형"
    )
    tight_box_2d: Optional[List[int]] = Field(
        None, description="크롭 이미지 기준 타이트 경계 [ymin, xmin, ymax, xmax] (0~1000 정수)"
    )
    caption_text: Optional[str] = Field(None, description="인접 캡션 텍스트 (있으면 원문 보존)")
    description_ko: str = Field("", description="간결한 한국어 설명")

    @field_validator("tight_box_2d", mode="before")
    @classmethod
    def _coerce_tight_box(cls, v: Any) -> Optional[List[int]]:
        if v is None:
            return None
        if isinstance(v, (list, tuple)) and len(v) == 4:
            out: List[int] = []
            for item in v:
                try:
                    fval = float(item)
                    if not math.isfinite(fval):
                        return None
                    out.append(max(0, min(1000, int(round(fval)))))
                except (TypeError, ValueError, OverflowError):
                    return None
            return out
        return None


class V2VisualRefinementResult(BaseModel):
    """VLM Step 1-A Part 2 배치 검증 결과."""

    items: List[V2VisualRefinementItem] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 공통 JSON 파싱 유틸리티
# ---------------------------------------------------------------------------


def parse_json_model(raw_text: str, schema_cls: Type[_T]) -> _T:
    """VLM 응답 텍스트에서 <think> 태그와 코드펜스를 제거하고 Pydantic 모델로 파싱합니다."""
    cleaned = _THINK_TAG_RE.sub("", raw_text or "").strip()
    cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()
    try:
        return schema_cls.model_validate_json(cleaned)
    except Exception:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        sub = cleaned[start : end + 1]
        sub = re.sub(r",\s*([}\]])", r"\1", sub)
        try:
            data = json.loads(sub)
            return schema_cls.model_validate(data)
        except Exception:
            pass

    raise ValueError(f"{schema_cls.__name__} JSON 파싱 실패: {cleaned[:240]}")


def _empty_usage() -> Dict[str, int]:
    return {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}


def _accumulate_usage(acc: Dict[str, int], delta: Optional[Dict[str, int]]) -> Dict[str, int]:
    if not delta:
        return acc
    for k in ("prompt_tokens", "output_tokens", "total_tokens"):
        acc[k] = acc.get(k, 0) + int(delta.get(k, 0) or 0)
    return acc


# ---------------------------------------------------------------------------
# 괘선 검출 (OpenCV 우선 + 순수 NumPy 모폴로지 폴백)
# ---------------------------------------------------------------------------


def _resize_gray_for_lines(image: Image.Image, max_dim: int = 1600) -> Tuple[np.ndarray, int, int]:
    gray_img = image.convert("L")
    try:
        w, h = gray_img.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            nw = max(32, int(round(w * scale)))
            nh = max(32, int(round(h * scale)))
            resized = gray_img.resize((nw, nh), Image.Resampling.BILINEAR)
            gray_img.close()
            gray_img = resized
        arr = np.array(gray_img, dtype=np.uint8, copy=True)
        return arr, arr.shape[1], arr.shape[0]
    finally:
        gray_img.close()


def _adaptive_ink_binary_numpy(gray: np.ndarray, radius: int = 15, offset: float = 14.0) -> np.ndarray:
    """적분 영상(Summed Area Table) 기반 O(H*W) 적응형 이진화."""
    arr = gray.astype(np.float32)
    h, w = arr.shape
    r = max(3, min(radius, max(3, min(h, w) // 4)))
    padded = np.pad(arr, ((r, r), (r, r)), mode="edge")
    sat = np.pad(padded, ((1, 0), (1, 0)), mode="constant", constant_values=0.0)
    sat = sat.cumsum(axis=0).cumsum(axis=1)
    k = 2 * r + 1
    local_sum = sat[k:, k:] - sat[:-k, k:] - sat[k:, :-k] + sat[:-k, :-k]
    local_mean = local_sum / float(k * k)
    ink = (local_mean - arr) > offset
    return ink


def _morph_open_1d_horizontal_numpy(mask: np.ndarray, kernel_len: int, gap_tol: int = 2) -> np.ndarray:
    """순수 NumPy cumsum 기반 고속 1D 수평 열림(침식->팽창) 연산."""
    h, w = mask.shape
    k = max(3, min(int(kernel_len), w))
    if k <= 1 or w < k:
        return np.zeros_like(mask, dtype=bool)

    # 작은 인쇄 끊김 보정 (최대 3px 수평 팽창 후 누적합 침식)
    bridged = mask.copy()
    if w >= 3:
        bridged[:, 1:-1] |= mask[:, :-2] & mask[:, 2:]

    cs = np.pad(bridged.astype(np.int32), ((0, 0), (1, 0)), mode="constant")
    cs = cs.cumsum(axis=1)
    win_sum = cs[:, k:] - cs[:, :-k]
    min_required = max(1, k - min(gap_tol, k // 5))
    eroded = win_sum >= min_required

    # 팽창: eroded의 참 위치에서 [x, x+k)를 모두 True로 복원
    dil_diff = np.zeros((h, w + 1), dtype=np.int32)
    ys, xs = np.nonzero(eroded)
    if len(ys) == 0:
        return np.zeros_like(mask, dtype=bool)
    np.add.at(dil_diff, (ys, xs), 1)
    np.add.at(dil_diff, (ys, np.minimum(w, xs + k)), -1)
    dilated = np.cumsum(dil_diff[:, :w], axis=1) > 0
    return dilated & bridged


def _extract_line_masks_cv2(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    h, w = gray.shape
    block_sz = max(15, (min(w, h) // 35) | 1)
    block_sz = min(51, block_sz)
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        block_sz,
        14,
    )
    # 밝은 배경 내 굵은 흑색 선(합성 테스트 등)을 보강하되 어두운 사진 내부 오탐 방지
    if float(np.percentile(gray, 85)) > 185:
        bright_bg = cv2.dilate(gray, np.ones((21, 21), np.uint8)) > 180
        binary = np.where((gray < 110) & bright_bg, 255, binary).astype(np.uint8)

    h_len = max(18, int(round(w * 0.042)))
    v_len = max(18, int(round(h * 0.042)))

    h_close = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
    h_open = cv2.morphologyEx(h_close, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1)))

    v_close = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
    v_open = cv2.morphologyEx(v_close, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len)))

    return h_open > 0, v_open > 0


def _extract_line_masks_numpy(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    h, w = gray.shape
    ink = _adaptive_ink_binary_numpy(gray, radius=15, offset=14.0)
    # 밝은 배경 내 굵은 흑색 선 보강
    if float(np.percentile(gray, 85)) > 185:
        ink |= (gray < 95)

    h_len = max(18, int(round(w * 0.042)))
    v_len = max(18, int(round(h * 0.042)))

    h_mask = _morph_open_1d_horizontal_numpy(ink, h_len, gap_tol=2)
    v_mask = _morph_open_1d_horizontal_numpy(ink.T, v_len, gap_tol=2).T
    return h_mask, v_mask


def _extract_segments_from_horiz_mask(
    mask: np.ndarray,
    img_w: int,
    img_h: int,
    min_len_norm: float = 35.0,
    max_thick_norm: float = 22.0,
    min_aspect: float = 3.5,
) -> List[Tuple[float, float, float, float]]:
    """이진 수평선 마스크에서 정규화된 (ymin, xmin, ymax, xmax) 선분 목록을 추출합니다."""
    h, w = mask.shape
    min_len_px = max(12, int(round((min_len_norm / 1000.0) * w)))
    max_thick_px = max(4, int(round((max_thick_norm / 1000.0) * h)))

    raw_runs: List[Tuple[int, int, int]] = []  # (y, x0, x1)
    ys_active = np.nonzero(mask.any(axis=1))[0]
    for y in ys_active:
        row = mask[y]
        padded = np.empty(w + 2, dtype=np.int8)
        padded[0] = 0
        padded[1:-1] = row.astype(np.int8)
        padded[-1] = 0
        diffs = np.diff(padded)
        starts = np.nonzero(diffs == 1)[0]
        ends = np.nonzero(diffs == -1)[0]
        for s, e in zip(starts, ends):
            if (e - s) >= max(8, min_len_px // 2):
                raw_runs.append((int(y), int(s), int(e)))

    if not raw_runs:
        return []

    # 인접 행의 중첩 수평 런을 선분 컴포넌트로 병합
    components: List[Dict[str, Any]] = []
    active: List[Dict[str, Any]] = []
    for y, x0, x1 in raw_runs:
        still_active: List[Dict[str, Any]] = []
        matched: Optional[Dict[str, Any]] = None
        for comp in active:
            if y - comp["y1"] > 2:
                components.append(comp)
                continue
            still_active.append(comp)
            ov = min(x1, comp["x1"]) - max(x0, comp["x0"])
            min_span = min(x1 - x0, comp["x1"] - comp["x0"])
            if matched is None and ov >= max(4, int(0.45 * min_span)):
                matched = comp
        active = still_active
        if matched is not None:
            matched["y1"] = y
            matched["x0"] = min(matched["x0"], x0)
            matched["x1"] = max(matched["x1"], x1)
        else:
            active.append({"y0": y, "y1": y, "x0": x0, "x1": x1})

    components.extend(active)

    segments: List[Tuple[float, float, float, float]] = []
    for comp in components:
        cw = comp["x1"] - comp["x0"]
        ch = comp["y1"] - comp["y0"] + 1
        if cw < min_len_px or ch > max_thick_px:
            continue
        if (cw / float(max(1, ch))) < min_aspect:
            continue
        ymin = round((comp["y0"] / float(h)) * 1000.0, 2)
        ymax = round(((comp["y1"] + 1) / float(h)) * 1000.0, 2)
        xmin = round((comp["x0"] / float(w)) * 1000.0, 2)
        xmax = round((comp["x1"] / float(w)) * 1000.0, 2)
        segments.append((ymin, xmin, ymax, xmax))

    return _merge_collinear_lines(segments, is_horizontal=True)


def _merge_collinear_lines(
    lines: List[Tuple[float, float, float, float]],
    is_horizontal: bool,
    pos_tol: float = 4.0,
    gap_tol: float = 16.0,
) -> List[Tuple[float, float, float, float]]:
    """동일 선상에 놓인 짧은 괘선 파편들을 병합합니다."""
    if not lines:
        return []

    def _center(seg: Tuple[float, float, float, float]) -> float:
        return 0.5 * (seg[0] + seg[2]) if is_horizontal else 0.5 * (seg[1] + seg[3])

    def _span(seg: Tuple[float, float, float, float]) -> Tuple[float, float]:
        return (seg[1], seg[3]) if is_horizontal else (seg[0], seg[2])

    ordered = sorted(lines, key=lambda s: (_center(s), _span(s)[0]))
    merged: List[Tuple[float, float, float, float]] = []

    for seg in ordered:
        c = _center(seg)
        s0, s1 = _span(seg)
        if not merged:
            merged.append(seg)
            continue

        placed = False
        for i in range(len(merged) - 1, -1, -1):
            prev = merged[i]
            pc = _center(prev)
            if abs(c - pc) > pos_tol:
                if c - pc > pos_tol * 2:
                    break
                continue
            p0, p1 = _span(prev)
            if s0 <= p1 + gap_tol and s1 >= p0 - gap_tol:
                if is_horizontal:
                    merged[i] = (
                        min(prev[0], seg[0]),
                        min(p0, s0),
                        max(prev[2], seg[2]),
                        max(p1, s1),
                    )
                else:
                    merged[i] = (
                        min(p0, s0),
                        min(prev[1], seg[1]),
                        max(p1, s1),
                        max(prev[3], seg[3]),
                    )
                placed = True
                break
        if not placed:
            merged.append(seg)

    return merged


def _find_enclosed_boxes_from_lines(
    h_lines: List[Tuple[float, float, float, float]],
    v_lines: List[Tuple[float, float, float, float]],
    tol: float = 15.0,
) -> List[Box]:
    """수평 괘선과 수직 괘선의 교차로부터 닫힌 테두리 박스(광고/공고/박스 기사)를 복원합니다."""
    if len(h_lines) < 2 or len(v_lines) < 2:
        return []

    h_sorted = sorted(h_lines, key=lambda s: (0.5 * (s[0] + s[2]), s[1]))
    v_sorted = sorted(v_lines, key=lambda s: (0.5 * (s[1] + s[3]), s[0]))

    candidates: List[Box] = []
    n_h = len(h_sorted)
    for i in range(n_h):
        ht = h_sorted[i]
        yt = 0.5 * (ht[0] + ht[2])
        for j in range(i + 1, n_h):
            hb = h_sorted[j]
            yb = 0.5 * (hb[0] + hb[2])
            height = yb - yt
            if height < 28.0 or height > 920.0:
                continue

            ox0 = max(ht[1], hb[1])
            ox1 = min(ht[3], hb[3])
            if ox1 - ox0 < 45.0:
                continue

            # [yt, yb] 구간을 최소 68% 이상 수직 커버하는 수직선 수집
            matching_vs: List[float] = []
            for v in v_sorted:
                vx = 0.5 * (v[1] + v[3])
                if vx < ox0 - tol or vx > ox1 + tol:
                    continue
                cov = min(v[2], yb + tol) - max(v[0], yt - tol)
                if cov >= 0.68 * height:
                    if not matching_vs or abs(vx - matching_vs[-1]) > 8.0:
                        matching_vs.append(vx)

            if len(matching_vs) < 2:
                continue

            # 인접한 수직선 쌍만 폐쇄 셀로 등록 (페이지 전체 가로지르는 괘선의 과대 결합 방지)
            for k in range(len(matching_vs) - 1):
                xl = max(0.0, min(1000.0, matching_vs[k]))
                xr = max(0.0, min(1000.0, matching_vs[k + 1]))
                width = xr - xl
                if width < 45.0:
                    continue
                if width > 930.0 and height > 930.0:
                    continue
                candidates.append(
                    Box(
                        ymin=round(max(0.0, yt), 2),
                        xmin=round(xl, 2),
                        ymax=round(min(1000.0, yb), 2),
                        xmax=round(xr, 2),
                    )
                )

    # 중복/이중테두리 제거 (면적이 작은 내부/단일 박스 우선 보존)
    deduped: List[Box] = []
    for cand in sorted(candidates, key=lambda b: (b.xmax - b.xmin) * (b.ymax - b.ymin)):
        if any(calculate_box_iou(cand, ex) >= 0.72 for ex in deduped):
            continue
        deduped.append(cand)

    return sorted(deduped, key=lambda b: (b.ymin, b.xmin))


def detect_newspaper_rule_lines(image: Image.Image) -> RuleLinesResult:
    """신문 지면 이미지에서 수평/수직 단 구분 괘선 및 폐쇄 테두리 박스(0~1000 정규화)를 검출합니다.

    OpenCV(`cv2`)가 설치되어 있으면 고속 OpenCV 모폴로지를 사용하고,
    설치되어 있지 않으면 순수 NumPy 적분영상+cumsum 1D 모폴로지 폴백을 사용합니다.
    """
    gray, w, h = _resize_gray_for_lines(image, max_dim=1600)
    if w < 24 or h < 24:
        return RuleLinesResult()

    if cv2 is not None:
        h_mask, v_mask = _extract_line_masks_cv2(gray)
    else:
        h_mask, v_mask = _extract_line_masks_numpy(gray)

    h_lines = _extract_segments_from_horiz_mask(h_mask, w, h)
    # 수직선 마스크를 전치(T)하여 동일 추출 로직 재사용 후 좌표 복원
    v_transposed = _extract_segments_from_horiz_mask(v_mask.T, h, w)
    v_lines_raw = [(xmin, ymin, xmax, ymax) for (ymin, xmin, ymax, xmax) in v_transposed]
    v_lines = _merge_collinear_lines(v_lines_raw, is_horizontal=False)

    enclosed = _find_enclosed_boxes_from_lines(h_lines, v_lines)

    return RuleLinesResult(
        horizontal_lines=h_lines,
        vertical_lines=v_lines,
        enclosed_boxes=enclosed,
    )


# ---------------------------------------------------------------------------
# 괘선 스냅 & Class-Aware NMS & 반전 배너 휴리스틱
# ---------------------------------------------------------------------------


def snap_boxes_to_rule_lines(
    blocks: List[DetectedLayoutBlock],
    rule_lines: RuleLinesResult,
    snap_tol: float = 12.0,
) -> List[DetectedLayoutBlock]:
    """블록의 상하좌우 경계를 근접한 강한 수평/수직 괘선에 스냅합니다 (최소 크기 5단위 미만 붕괴 방지)."""
    if not blocks or (not rule_lines.horizontal_lines and not rule_lines.vertical_lines):
        return list(blocks)

    min_size = 5.0
    snapped: List[DetectedLayoutBlock] = []

    for blk in blocks:
        ymin, xmin, ymax, xmax = blk.box.ymin, blk.box.xmin, blk.box.ymax, blk.box.xmax
        bw = max(1.0, xmax - xmin)
        bh = max(1.0, ymax - ymin)

        best_top: Optional[Tuple[float, float]] = None
        best_bot: Optional[Tuple[float, float]] = None
        for hy0, hx0, hy1, hx1 in rule_lines.horizontal_lines:
            ov_x = min(xmax, hx1) - max(xmin, hx0)
            if ov_x < min(20.0, bw * 0.35):
                continue
            hy = 0.5 * (hy0 + hy1)
            dt = abs(ymin - hy)
            if dt <= snap_tol and (best_top is None or dt < best_top[0]):
                best_top = (dt, hy)
            db = abs(ymax - hy)
            if db <= snap_tol and (best_bot is None or db < best_bot[0]):
                best_bot = (db, hy)

        new_ymin = best_top[1] if best_top is not None else ymin
        new_ymax = best_bot[1] if best_bot is not None else ymax
        if new_ymax - new_ymin < min_size:
            new_ymin, new_ymax = ymin, ymax

        best_left: Optional[Tuple[float, float]] = None
        best_right: Optional[Tuple[float, float]] = None
        for vy0, vx0, vy1, vx1 in rule_lines.vertical_lines:
            ov_y = min(ymax, vy1) - max(ymin, vy0)
            if ov_y < min(20.0, bh * 0.35):
                continue
            vx = 0.5 * (vx0 + vx1)
            dl = abs(xmin - vx)
            if dl <= snap_tol and (best_left is None or dl < best_left[0]):
                best_left = (dl, vx)
            dr = abs(xmax - vx)
            if dr <= snap_tol and (best_right is None or dr < best_right[0]):
                best_right = (dr, vx)

        new_xmin = best_left[1] if best_left is not None else xmin
        new_xmax = best_right[1] if best_right is not None else xmax
        if new_xmax - new_xmin < min_size:
            new_xmin, new_xmax = xmin, xmax

        new_box = Box(
            ymin=round(max(0.0, min(1000.0, new_ymin)), 2),
            xmin=round(max(0.0, min(1000.0, new_xmin)), 2),
            ymax=round(max(0.0, min(1000.0, new_ymax)), 2),
            xmax=round(max(0.0, min(1000.0, new_xmax)), 2),
        )
        snapped.append(blk.model_copy(update={"box": new_box}))

    return snapped


def _box_containment_ratio(inner: Box, outer: Box) -> float:
    inter_w = max(0.0, min(inner.xmax, outer.xmax) - max(inner.xmin, outer.xmin))
    inter_h = max(0.0, min(inner.ymax, outer.ymax) - max(inner.ymin, outer.ymin))
    inter = inter_w * inter_h
    area_in = max(0.0, inner.xmax - inner.xmin) * max(0.0, inner.ymax - inner.ymin)
    if area_in <= 0.0:
        return 0.0
    return inter / area_in


def apply_class_aware_nms(
    blocks: List[DetectedLayoutBlock],
    iou_thresh: float = 0.45,
) -> List[DetectedLayoutBlock]:
    """동일 라벨 내 중복·과도 중첩 박스를 score 순으로 억제합니다 (Class-Aware NMS)."""
    if len(blocks) <= 1:
        return list(blocks)

    by_label: Dict[str, List[DetectedLayoutBlock]] = {}
    for blk in blocks:
        by_label.setdefault(blk.label, []).append(blk)

    kept_all: List[DetectedLayoutBlock] = []
    for _label, group in by_label.items():
        sorted_grp = sorted(
            group,
            key=lambda b: (b.score, (b.box.xmax - b.box.xmin) * (b.box.ymax - b.box.ymin)),
            reverse=True,
        )
        kept_grp: List[DetectedLayoutBlock] = []
        for cand in sorted_grp:
            cand_area = max(1e-6, (cand.box.xmax - cand.box.xmin) * (cand.box.ymax - cand.box.ymin))
            suppressed = False
            replace_indices: List[int] = []
            for k_idx, k in enumerate(kept_grp):
                k_area = max(1e-6, (k.box.xmax - k.box.xmin) * (k.box.ymax - k.box.ymin))
                # 동일 라벨 내 작은 파편이 더 큰 블록에 88% 이상 포함되고 면적 차가 1.5배 이상이면 큰 블록으로 대체
                if _box_containment_ratio(k.box, cand.box) >= 0.88 and cand_area >= 1.5 * k_area:
                    replace_indices.append(k_idx)
                    continue
                iou = calculate_box_iou(cand.box, k.box)
                if iou >= iou_thresh:
                    suppressed = True
                    break
                # 동일 라벨 내 포함(nested) 중복 박스 억제 (작은 파편이 큰 본문 박스에 88% 이상 포함될 때)
                if _box_containment_ratio(cand.box, k.box) >= 0.88:
                    suppressed = True
                    break
            if not suppressed:
                if replace_indices:
                    kept_grp = [k for idx_k, k in enumerate(kept_grp) if idx_k not in set(replace_indices)]
                kept_grp.append(cand)
        kept_all.extend(kept_grp)

    kept_all.sort(key=lambda b: (b.reading_order, b.box.ymin, b.box.xmin))
    return kept_all


def suppress_cross_label_duplicates(
    blocks: List[DetectedLayoutBlock],
    iou_thresh: float = 0.72,
    table_contain_thresh: float = 0.85,
) -> List[DetectedLayoutBlock]:
    """타일 병합/이종 라벨 간 거의 동일한 위치(IoU>=0.72) 중복 박스와 표 내부 텍스트 파편을 제거합니다."""
    if len(blocks) <= 1:
        return list(blocks)

    def _priority(blk: DetectedLayoutBlock) -> Tuple[float, int]:
        lbl = blk.label.lower()
        rank_map = {
            "table": 5,
            "image": 5,
            "figure": 5,
            "photo": 5,
            "cartoon": 5,
            "illustration": 5,
            "chart": 5,
            "advertisement": 5,
            "doc_title": 4,
            "paragraph_title": 3,
            "header": 2,
            "number": 1,
            "text": 1,
        }
        return (round(float(blk.score), 3), rank_map.get(lbl, 0))

    ordered = sorted(blocks, key=_priority, reverse=True)
    kept: List[DetectedLayoutBlock] = []
    for cand in ordered:
        c_lbl = cand.label.lower()
        suppressed = False
        for k in kept:
            k_lbl = k.label.lower()
            if c_lbl == k_lbl:
                continue
            # 1) 표(table) 안에 완전히 포함된 텍스트/소제목 파편 제거
            if k_lbl == "table" and k.score >= 0.50 and c_lbl in {"text", "paragraph_title", "number"}:
                if _box_containment_ratio(cand.box, k.box) >= table_contain_thresh:
                    suppressed = True
                    break
            # 2) 서로 다른 라벨이 거의 동일한 박스(IoU >= 0.72)를 중복 예측한 경우 상위 1개만 유지
            if calculate_box_iou(cand.box, k.box) >= iou_thresh:
                suppressed = True
                break
        if not suppressed:
            kept.append(cand)

    kept.sort(key=lambda b: (b.reading_order, b.box.ymin, b.box.xmin))
    return kept


def is_suspected_inverted_banner(image: Image.Image, box: Box) -> bool:
    """검은/어두운 배경 위에 흰 글씨(또는 음영 망점 배너)가 인쇄된 반전 제목 배너인지 픽셀 휴리스틱으로 판별합니다."""
    w, h = image.size
    left, top, right, bottom = denormalize_box(box, w, h, padding_ratio=0.0)
    cw = right - left
    ch = bottom - top
    if cw < 12 or ch < 12:
        return False

    ar = max(cw / float(max(1, ch)), ch / float(max(1, cw)))
    if ar < 1.8:
        return False

    # 외곽 괘선 간섭을 피하기 위해 내부 5% 여백 크롭
    mx = max(1, int(cw * 0.05))
    my = max(1, int(ch * 0.05))
    if cw - 2 * mx >= 8 and ch - 2 * my >= 8:
        cropped = image.crop((left + mx, top + my, right - mx, bottom - my))
    else:
        cropped = image.crop((left, top, right, bottom))
    try:
        gray_crop = cropped.convert("L")
        try:
            arr = np.array(gray_crop, dtype=np.float32, copy=True)
        finally:
            gray_crop.close()
    finally:
        cropped.close()
    if arr.size < 36:
        return False

    p15, p50, p85, p90 = np.percentile(arr, [15, 50, 85, 90])
    mean_val = float(arr.mean())
    dark_frac = float((arr < 125.0).mean())
    bright_frac = float((arr > 165.0).mean())

    # 장축 방향 에지 변화율(글자 획 빈도) 확인
    long_axis = 1 if cw >= ch else 0
    profile_diff = np.abs(np.diff(arr, axis=long_axis)).mean()

    # Case A: 전형적인 흑백 반전 배너 (어두운 바탕 + 밝은 흰 글씨 획)
    if p50 < 125.0 and dark_frac >= 0.40 and (p90 - p15) >= 60.0 and bright_frac >= 0.05:
        return True

    # Case B: 망점/음영 배경의 세장형 제목 배너 ('김학수 박사 학장 취임', '國立安東大에 바란다' 등)
    if (
        ar >= 2.3
        and mean_val < 178.0
        and p15 < 115.0
        and (p85 - p15) >= 75.0
        and dark_frac >= 0.18
        and bright_frac >= 0.12
        and profile_diff >= 6.0
    ):
        return True

    return False


# ---------------------------------------------------------------------------
# PP-DocLayoutV4 검출기 (Lazy-load + OpenCV/NumPy 폴백 내장)
# ---------------------------------------------------------------------------


class PPDocLayoutV4Detector:
    """PaddlePaddle/PP-DocLayoutV4_safetensors 레이아웃 검출기 래퍼.

    `transformers`와 `torch`는 `mock_mode=False`이고 실제 `detect()`가 호출될 때만 지연 로드합니다.
    라이브러리 미설치 환경이나 `mock_mode=True`에서는 OpenCV/NumPy 투영·괘선 분할기로 안전하게 폴백합니다.
    """

    def __init__(
        self,
        model_id: str = PADDLE_LAYOUT_MODEL,
        threshold: float = 0.30,
        device: Optional[str] = None,
        mock_mode: bool = False,
        tiled_highres: bool = True,
    ) -> None:
        self.model_id = model_id
        self.threshold = float(threshold)
        self.device = device
        self.mock_mode = bool(mock_mode)
        self.tiled_highres = bool(tiled_highres)
        self._processor: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._resolved_device: Optional[str] = None
        self._fallback_reason: Optional[str] = None

    def _ensure_model_loaded(self) -> bool:
        if self.mock_mode:
            self._fallback_reason = "mock_mode"
            return False
        if self._model is not None and self._processor is not None:
            return True
        if self._fallback_reason is not None:
            return False

        try:
            import torch  # type: ignore
            from transformers import AutoImageProcessor, AutoModelForObjectDetection  # type: ignore
        except ImportError as exc:
            self._fallback_reason = f"missing dependency: {exc}"
            logger.info("[Stage1A] torch/transformers 미설치로 OpenCV/NumPy 폴백 검출기를 사용합니다.")
            return False

        target_dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            processor = AutoImageProcessor.from_pretrained(self.model_id)
            model = AutoModelForObjectDetection.from_pretrained(self.model_id)
            model.to(target_dev)
            model.eval()
            self._torch = torch
            self._processor = processor
            self._model = model
            self._resolved_device = target_dev
            return True
        except Exception as exc:
            self._fallback_reason = f"model load error: {exc}"
            logger.warning(f"[Stage1A] PP-DocLayoutV4 모델 로드 실패 ({exc}), 폴백 검출기로 전환합니다.")
            return False

    def _run_transformer_single(self, rgb_image: Image.Image) -> List[DetectedLayoutBlock]:
        torch = self._torch
        w, h = rgb_image.size
        inputs = self._processor(images=rgb_image, return_tensors="pt")
        if self._resolved_device and self._resolved_device != "cpu":
            inputs = {k: v.to(self._resolved_device) if hasattr(v, "to") else v for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)

        res = self._processor.post_process_object_detection(
            outputs,
            threshold=self.threshold,
            target_sizes=[(h, w)],
        )[0]

        scores = res["scores"]
        labels = res["labels"]
        boxes = res["boxes"]
        polygons = res.get("polygon_points")
        if polygons is None:
            polygons = [None] * len(scores)
        order_seqs = res.get("order_seq")
        if order_seqs is None:
            order_seqs = list(range(len(scores)))

        id2label = getattr(self._model.config, "id2label", {}) or {}
        raw_blocks: List[DetectedLayoutBlock] = []

        for idx, (sc, lb, bx, poly, oseq) in enumerate(zip(scores, labels, boxes, polygons, order_seqs)):
            score_val = float(sc.item()) if hasattr(sc, "item") else float(sc)
            label_id = int(lb.item()) if hasattr(lb, "item") else int(lb)
            label_name = str(id2label.get(label_id, id2label.get(str(label_id), "text")))

            coords = bx.tolist() if hasattr(bx, "tolist") else list(bx)
            x0, y0, x1, y1 = coords[0], coords[1], coords[2], coords[3]
            norm_box = Box(
                ymin=round(max(0.0, min(1000.0, (y0 / float(max(1, h))) * 1000.0)), 2),
                xmin=round(max(0.0, min(1000.0, (x0 / float(max(1, w))) * 1000.0)), 2),
                ymax=round(max(0.0, min(1000.0, (y1 / float(max(1, h))) * 1000.0)), 2),
                xmax=round(max(0.0, min(1000.0, (x1 / float(max(1, w))) * 1000.0)), 2),
            )

            norm_poly: Optional[List[Point]] = None
            if poly is not None:
                poly_pts = poly.tolist() if hasattr(poly, "tolist") else list(poly)
                if len(poly_pts) >= 3:
                    norm_poly = [
                        Point(
                            x=round(max(0.0, min(1000.0, (float(pt[0]) / float(max(1, w))) * 1000.0)), 2),
                            y=round(max(0.0, min(1000.0, (float(pt[1]) / float(max(1, h))) * 1000.0)), 2),
                        )
                        for pt in poly_pts
                    ]

            ord_val = int(oseq.item()) if hasattr(oseq, "item") else int(oseq)
            raw_blocks.append(
                DetectedLayoutBlock(
                    block_id=f"blk_{idx + 1:03d}",
                    label=label_name,
                    score=round(score_val, 4),
                    box=norm_box,
                    polygon=norm_poly,
                    reading_order=ord_val,
                )
            )

        return raw_blocks

    def _detect_with_transformer(self, rgb_image: Image.Image) -> List[DetectedLayoutBlock]:
        """전체 지면 + (고해상도 신문 스캔 시) 상/하 55% 2분할 오버랩 추론을 병합해 세로/소형 본문 누락을 방지합니다."""
        raw_blocks = self._run_transformer_single(rgb_image)
        w, h = rgb_image.size
        if not self.tiled_highres or max(w, h) < 2200:
            return raw_blocks

        full_blocks = list(raw_blocks)
        # 상/하 55% 오버랩 2분할로 800x800 입력 리사이즈 손실 보완
        for y0_frac, y1_frac in ((0.0, 0.55), (0.45, 1.0)):
            py0 = int(round(h * y0_frac))
            py1 = int(round(h * y1_frac))
            sub_h = py1 - py0
            if sub_h <= 0:
                continue
            sub_img = rgb_image.crop((0, py0, w, py1))
            try:
                tile_blocks = self._run_transformer_single(sub_img)
            finally:
                sub_img.close()

            is_top_tile = y0_frac == 0.0 and y1_frac < 1.0
            is_bot_tile = y0_frac > 0.0 and y1_frac == 1.0

            for blk in tile_blocks:
                ny0 = round(max(0.0, min(1000.0, (py0 + (blk.box.ymin / 1000.0) * sub_h) / float(h) * 1000.0)), 2)
                ny1 = round(max(0.0, min(1000.0, (py0 + (blk.box.ymax / 1000.0) * sub_h) / float(h) * 1000.0)), 2)
                remapped_box = Box(ymin=ny0, xmin=blk.box.xmin, ymax=ny1, xmax=blk.box.xmax)
                clipped_at_seam = (is_top_tile and blk.box.ymax >= 985.0) or (is_bot_tile and blk.box.ymin <= 15.0)
                if clipped_at_seam and any(
                    fb.label == blk.label
                    and _box_containment_ratio(remapped_box, fb.box) >= 0.85
                    and (
                        (is_top_tile and fb.box.ymax > ny1 + 15.0)
                        or (is_bot_tile and fb.box.ymin < ny0 - 15.0)
                    )
                    for fb in full_blocks
                ):
                    continue
                remapped_poly: Optional[List[Point]] = None
                if blk.polygon:
                    remapped_poly = [
                        Point(
                            x=pt.x,
                            y=round(max(0.0, min(1000.0, (py0 + (pt.y / 1000.0) * sub_h) / float(h) * 1000.0)), 2),
                        )
                        for pt in blk.polygon
                    ]
                raw_blocks.append(
                    blk.model_copy(
                        update={
                            "box": remapped_box,
                            "polygon": remapped_poly,
                        }
                    )
                )

        raw_blocks.sort(
            key=lambda b: (round(b.box.ymin / 40.0), round(b.box.xmin / 40.0), b.reading_order)
        )
        return [
            blk.model_copy(update={"reading_order": idx})
            for idx, blk in enumerate(raw_blocks, start=1)
        ]

    def _detect_fallback(self, rgb_image: Image.Image, rule_lines: RuleLinesResult) -> List[DetectedLayoutBlock]:
        """torch/transformers 미사용 시 괘선·잉크 투영 기반 레이아웃 분할 폴백."""
        gray, w, h = _resize_gray_for_lines(rgb_image, max_dim=1200)
        if w < 24 or h < 24:
            return []
        ink = _adaptive_ink_binary_numpy(gray, radius=13, offset=15.0)
        if float(np.percentile(gray, 85)) > 185:
            ink |= (gray < 110)

        # 수평/수직 괘선 좌표를 작업 해상도 픽셀 좌표로 변환해 셀/구획 분할
        y_splits = {0, h}
        for hy0, hx0, hy1, hx1 in rule_lines.horizontal_lines:
            if (hx1 - hx0) >= 120.0:
                yp = int(round(0.5 * (hy0 + hy1) / 1000.0 * h))
                if 10 < yp < h - 10:
                    y_splits.add(yp)
        sorted_ys = _collapse_close_ints(sorted(y_splits), min_gap=max(12, int(h * 0.02)))

        blocks: List[DetectedLayoutBlock] = []
        blk_idx = 0

        for yi in range(len(sorted_ys) - 1):
            y0, y1 = sorted_ys[yi], sorted_ys[yi + 1]
            if (y1 - y0) < max(10, int(h * 0.012)):
                continue

            # 현재 티어(단) 구간을 지나는 수직 괘선 탐색
            x_splits = {0, w}
            for vy0, vx0, vy1, vx1 in rule_lines.vertical_lines:
                vy0_px = vy0 / 1000.0 * h
                vy1_px = vy1 / 1000.0 * h
                ov = min(float(y1), vy1_px) - max(float(y0), vy0_px)
                if ov >= 0.45 * (y1 - y0):
                    xp = int(round(0.5 * (vx0 + vx1) / 1000.0 * w))
                    if 10 < xp < w - 10:
                        x_splits.add(xp)
            sorted_xs = _collapse_close_ints(sorted(x_splits), min_gap=max(12, int(w * 0.02)))

            for xi in range(len(sorted_xs) - 1):
                x0, x1 = sorted_xs[xi], sorted_xs[xi + 1]
                if (x1 - x0) < max(10, int(w * 0.015)):
                    continue

                cell_ink = ink[y0:y1, x0:x1]
                ink_density = float(cell_ink.mean())
                if ink_density < 0.015:
                    continue

                # 셀 내부 잉크 영역을 타이트 크롭 + 공백 분리
                sub_regions = _split_ink_cell(cell_ink, x0, y0, w, h)
                for sy0, sx0, sy1, sx1, dense in sub_regions:
                    nbox = Box(
                        ymin=round((sy0 / float(h)) * 1000.0, 2),
                        xmin=round((sx0 / float(w)) * 1000.0, 2),
                        ymax=round((sy1 / float(h)) * 1000.0, 2),
                        xmax=round((sx1 / float(w)) * 1000.0, 2),
                    )
                    bw = nbox.xmax - nbox.xmin
                    bh = nbox.ymax - nbox.ymin
                    if bw < 10.0 or bh < 8.0:
                        continue

                    ar = max(bw / max(1.0, bh), bh / max(1.0, bw))
                    if nbox.ymin < 130.0 and bh < 95.0 and bw > 140.0:
                        lbl = "header" if bh < 45.0 else "doc_title"
                    elif dense > 0.36 and ar < 1.85 and bw >= 45.0 and bh >= 45.0:
                        lbl = "image"
                    elif bh < 48.0 and bw > 80.0 and ar >= 2.2:
                        lbl = "paragraph_title"
                    else:
                        lbl = "text"

                    blk_idx += 1
                    blocks.append(
                        DetectedLayoutBlock(
                            block_id=f"blk_{blk_idx:03d}",
                            label=lbl,
                            score=0.75,
                            box=nbox,
                            reading_order=blk_idx,
                        )
                    )

        # 폐쇄 박스가 어떤 블록에도 충분히 덮이지 않았으면 광고/박스 후보로 추가
        for eb in rule_lines.enclosed_boxes:
            if not any(_box_containment_ratio(eb, b.box) >= 0.65 for b in blocks):
                blk_idx += 1
                blocks.append(
                    DetectedLayoutBlock(
                        block_id=f"blk_{blk_idx:03d}",
                        label="aside_text" if eb.ymin > 650.0 else "text",
                        score=0.70,
                        box=eb,
                        reading_order=blk_idx,
                    )
                )

        return blocks

    def detect(self, image: Image.Image) -> V2Stage1AResult:
        """입력 지면 이미지에서 레이아웃 블록 + 괘선 + 하단 광고 영역 + 반전 배너 의심 플래그를 추출합니다."""
        owns_rgb = image.mode != "RGB"
        rgb_image = image.convert("RGB") if owns_rgb else image
        try:
            rule_lines = detect_newspaper_rule_lines(rgb_image)

            if self._ensure_model_loaded():
                raw_blocks = self._detect_with_transformer(rgb_image)
                has_text_or_title = any(
                    b.label.lower() in {"text", "paragraph_title", "doc_title", "abstract", "aside_text"}
                    for b in raw_blocks
                )
                if not raw_blocks or (not has_text_or_title and len(raw_blocks) <= 2):
                    logger.info(
                        "[Stage1A] PP-DocLayoutV4 텍스트/제목 검출 부족(count=%d)으로 OpenCV/NumPy 폴백 검출기로 보완합니다.",
                        len(raw_blocks),
                    )
                    fb_blocks = self._detect_fallback(rgb_image, rule_lines)
                    if fb_blocks:
                        raw_blocks = fb_blocks
            else:
                raw_blocks = self._detect_fallback(rgb_image, rule_lines)

            nms_blocks = apply_class_aware_nms(raw_blocks, iou_thresh=0.45)
            dedup_blocks = suppress_cross_label_duplicates(nms_blocks, iou_thresh=0.72)
            snapped_blocks = snap_boxes_to_rule_lines(dedup_blocks, rule_lines, snap_tol=12.0)

            ad_boxes = detect_bottom_advertisement_boxes(rgb_image, rule_lines, snapped_blocks)
            promoted_blocks = promote_advertisement_blocks(snapped_blocks, ad_boxes)

            final_blocks: List[DetectedLayoutBlock] = []
            for idx, blk in enumerate(promoted_blocks, start=1):
                suspected = False
                if blk.label.lower() in VISUAL_CANDIDATE_LABELS:
                    suspected = is_suspected_inverted_banner(rgb_image, blk.box)
                final_blocks.append(
                    blk.model_copy(
                        update={
                            "block_id": f"blk_{idx:03d}",
                            "suspected_banner": suspected,
                        }
                    )
                )

            return V2Stage1AResult(
                blocks=final_blocks,
                rule_lines=rule_lines,
                image_size=rgb_image.size,
            )
        finally:
            if owns_rgb:
                rgb_image.close()


# 하위 호환 별칭: 기존 테스트/호출부는 V3 이름을 그대로 사용할 수 있습니다.
PPDocLayoutV3Detector = PPDocLayoutV4Detector


def detect_bottom_advertisement_boxes(
    image: Image.Image,
    rule_lines: RuleLinesResult,
    existing_blocks: List[DetectedLayoutBlock],
) -> List[Box]:
    """하단 가로 분리 괘선 아래의 상업 광고/축하 광고 영역을 세로 구분선과 여백 계곡 기준으로 분할합니다."""
    w, h = image.size
    if w < 100 or h < 100:
        return []

    # 1. y=620..880 구간에서 동일 y대역 수평 괘선 스팬 합산
    row_buckets: Dict[int, List[Tuple[float, float, float, float]]] = {}
    for hy0, hx0, hy1, hx1 in rule_lines.horizontal_lines:
        hy = 0.5 * (hy0 + hy1)
        if 620.0 <= hy <= 880.0 and (hx1 - hx0) >= 80.0:
            bkey = int(round(hy / 10.0))
            row_buckets.setdefault(bkey, []).append((hy, hx0, hy, hx1))

    candidate_tops: List[Tuple[float, float]] = []  # (y, total_span)
    for bkey, segs in row_buckets.items():
        intervals = sorted((s[1], s[3]) for s in segs)
        merged_span = 0.0
        cur_s, cur_e = intervals[0]
        for s, e in intervals[1:]:
            if s <= cur_e + 35.0:
                cur_e = max(cur_e, e)
            else:
                merged_span += cur_e - cur_s
                cur_s, cur_e = s, e
        merged_span += cur_e - cur_s
        if merged_span >= 540.0:
            avg_y = sum(s[0] for s in segs) / len(segs)
            candidate_tops.append((avg_y, merged_span))

    ad_boxes: List[Box] = []
    if candidate_tops:
        # 기사 영역과 광고 영역의 경계: 하단 640..840 중 가장 넓은 수평 괘선 우선, 커버리지 낮은 영역 선택
        best_top: Optional[float] = None
        best_score = -1.0
        for cand_y, span in sorted(candidate_tops, key=lambda x: x[0]):
            below_area = max(1.0, (965.0 - cand_y) * 940.0)
            covered_text = sum(
                (b.box.xmax - b.box.xmin) * (b.box.ymax - b.box.ymin)
                for b in existing_blocks
                if b.label.lower() in {"text", "paragraph_title"}
                and b.box.ymin >= cand_y - 12.0
            )
            cov_ratio = covered_text / below_area
            # 텍스트 블록 밀도가 52% 미만이면 광고 밴드일 확률이 매우 높음
            if cov_ratio < 0.52:
                score = span * (1.0 - cov_ratio)
                if score > best_score:
                    best_score = score
                    best_top = cand_y

        if best_top is not None:
            gray, gw, gh = _resize_gray_for_lines(image, max_dim=1400)
            ink = _adaptive_ink_binary_numpy(gray, radius=15, offset=15.0)
            y0_px = max(0, min(gh - 1, int(round((best_top / 1000.0) * gh))))
            y1_px = max(y0_px + 10, min(gh, int(round(0.972 * gh))))
            band = ink[y0_px:y1_px, :]

            if band.size > 0:
                # 하단 실제 잉크 끝 찾기
                row_dens = band.mean(axis=1)
                active_rows = np.nonzero(row_dens > 0.008)[0]
                if len(active_rows) > 0:
                    eff_y1_px = min(gh, y0_px + int(active_rows[-1]) + max(4, int(gh * 0.005)))
                    band = ink[y0_px:eff_y1_px, :]
                    ad_bottom = min(985.0, round((eff_y1_px / float(gh)) * 1000.0, 2))
                else:
                    ad_bottom = 965.0

                col_dens = band.mean(axis=0)
                active_cols = np.nonzero(col_dens > 0.008)[0]
                if len(active_cols) > 0:
                    xmin_norm = max(10.0, round((int(active_cols[0]) / float(gw)) * 1000.0, 2))
                    xmax_norm = min(990.0, round((int(active_cols[-1]) / float(gw)) * 1000.0, 2))

                    # 수직 분할선: 1) 세로 괘선, 2) 넓은 수직 여백 계곡(>= 18/1000)
                    splits: List[float] = [xmin_norm, xmax_norm]
                    band_h = max(1.0, ad_bottom - best_top)
                    for vy0, vx0, vy1, vx1 in rule_lines.vertical_lines:
                        vx = 0.5 * (vx0 + vx1)
                        if xmin_norm + 45.0 < vx < xmax_norm - 45.0:
                            ov = min(vy1, ad_bottom) - max(vy0, best_top)
                            if ov >= 0.45 * band_h:
                                splits.append(round(vx, 2))

                    # 수직 여백 계곡 탐색
                    min_valley_px = max(8, int(round(0.017 * gw)))
                    low_cols = col_dens < 0.016
                    run = 0
                    v_start = 0
                    for x in range(int(active_cols[0]), int(active_cols[-1]) + 1):
                        if low_cols[x]:
                            if run == 0:
                                v_start = x
                            run += 1
                        else:
                            if run >= min_valley_px:
                                mid_norm = round(((v_start + x - 1) * 0.5 / float(gw)) * 1000.0, 2)
                                if xmin_norm + 55.0 < mid_norm < xmax_norm - 55.0:
                                    splits.append(mid_norm)
                            run = 0

                    splits = sorted(splits)
                    merged_splits = [splits[0]]
                    for sp in splits[1:]:
                        if sp - merged_splits[-1] >= 65.0:
                            merged_splits.append(sp)
                    if xmax_norm - merged_splits[-1] < 65.0 and len(merged_splits) > 1:
                        merged_splits[-1] = xmax_norm
                    elif merged_splits[-1] < xmax_norm:
                        merged_splits.append(xmax_norm)

                    for xl, xr in zip(merged_splits[:-1], merged_splits[1:]):
                        if (xr - xl) < 65.0 or (ad_bottom - best_top) < 55.0:
                            continue
                        sub_x0 = max(0, int(round((xl / 1000.0) * gw)))
                        sub_x1 = min(gw, int(round((xr / 1000.0) * gw)))
                        if sub_x1 > sub_x0 and float(band[:, sub_x0:sub_x1].mean()) >= 0.012:
                            ad_boxes.append(
                                Box(
                                    ymin=round(best_top, 2),
                                    xmin=round(xl, 2),
                                    ymax=round(ad_bottom, 2),
                                    xmax=round(xr, 2),
                                )
                            )

    # 2. 하단 폐쇄 테두리 박스 중 누락된 개별 광고 박스 보충
    for eb in rule_lines.enclosed_boxes:
        if eb.ymin < 650.0:
            continue
        if (eb.xmax - eb.xmin) < 70.0 or (eb.ymax - eb.ymin) < 50.0:
            continue
        if any(calculate_box_iou(eb, ab) >= 0.40 for ab in ad_boxes):
            continue
        ad_boxes.append(eb)

    return sorted(ad_boxes, key=lambda b: (b.ymin, b.xmin))


def promote_advertisement_blocks(
    blocks: List[DetectedLayoutBlock],
    ad_boxes: List[Box],
) -> List[DetectedLayoutBlock]:
    """확정된 광고 영역 내부의 파편 블록을 통합하고 `label='advertisement'` 블록으로 승격합니다."""
    if not ad_boxes:
        return list(blocks)

    kept: List[DetectedLayoutBlock] = []
    for blk in blocks:
        if any(_box_containment_ratio(blk.box, ab) >= 0.55 for ab in ad_boxes):
            continue
        kept.append(blk)

    base_order = max((b.reading_order for b in kept), default=0)
    for idx, ab in enumerate(ad_boxes, start=1):
        kept.append(
            DetectedLayoutBlock(
                block_id=f"ad_cand_{idx:02d}",
                label="advertisement",
                score=0.88,
                box=ab,
                reading_order=base_order + idx,
            )
        )
    return kept


def _collapse_close_ints(vals: List[int], min_gap: int) -> List[int]:
    if not vals:
        return []
    out = [vals[0]]
    for v in vals[1:]:
        if v - out[-1] >= min_gap:
            out.append(v)
    if out[-1] != vals[-1]:
        if vals[-1] - out[-1] < min_gap and len(out) > 1:
            out[-1] = vals[-1]
        elif vals[-1] > out[-1]:
            out.append(vals[-1])
    return out


def _split_ink_cell(
    cell_ink: np.ndarray,
    x_off: int,
    y_off: int,
    page_w: int,
    page_h: int,
) -> List[Tuple[int, int, int, int, float]]:
    """단일 괘선 셀 내부의 잉크를 수평 공백 밴드로 분할하고 타이트 경계를 반환합니다."""
    ch, cw = cell_ink.shape
    row_proj = cell_ink.mean(axis=1)
    min_gap_h = max(4, int(round(page_h * 0.008)))

    # 연속 공백 행을 기준으로 수직 밴드 분할
    is_ink_row = row_proj > 0.012
    bands: List[Tuple[int, int]] = []
    in_band = False
    b_start = 0
    blank_run = 0
    for r in range(ch):
        if is_ink_row[r]:
            if not in_band:
                b_start = r
                in_band = True
            blank_run = 0
        else:
            if in_band:
                blank_run += 1
                if blank_run >= min_gap_h:
                    bands.append((b_start, r - blank_run + 1))
                    in_band = False
                    blank_run = 0
    if in_band:
        bands.append((b_start, ch))

    regions: List[Tuple[int, int, int, int, float]] = []
    for by0, by1 in bands:
        sub = cell_ink[by0:by1, :]
        if sub.size == 0 or not sub.any():
            continue
        col_proj = sub.mean(axis=0) > 0.012
        xs = np.nonzero(col_proj)[0]
        ys = np.nonzero(sub.mean(axis=1) > 0.005)[0]
        if len(xs) == 0 or len(ys) == 0:
            continue
        sy0 = y_off + by0 + int(ys[0])
        sy1 = y_off + by0 + int(ys[-1]) + 1
        sx0 = x_off + int(xs[0])
        sx1 = x_off + int(xs[-1]) + 1
        dense = float(sub[int(ys[0]) : int(ys[-1]) + 1, int(xs[0]) : int(xs[-1]) + 1].mean())
        regions.append((sy0, sx0, sy1, sx1, dense))

    return regions


# ---------------------------------------------------------------------------
# VLM Step 1-A Part 2: 반전 배너 재분류 & 시각 자산 캡션 배제 타이트 크롭
# ---------------------------------------------------------------------------


_VISUAL_REFINEMENT_SYSTEM_PROMPT = """당신은 1950년대~2000년대 한국 대학신문 레이아웃 정밀 검증 AI입니다.
입력으로 주어진 각 크롭 이미지는 초기 레이아웃 검출기가 'image(사진/그림)' 후보로 잡은 영역(주변 여백 포함)입니다.

각 이미지에 대해 순서대로 다음 두 가지를 판별하십시오:
1. **반전/음영 제목 배너 오탐 판별 (`is_text_banner`)**:
   - 검은 바탕 흰 글씨(흑백 반전 배너, 예: '대학 교육 목표 설정', '개교 및 입학식 성료', '國立安東大에 바란다'), 음영 바탕 제목 배너('김학수 박사 학장 취임'), 또는 기사 큰 제목 글자 1~2자/장식 제목 박스인 경우 반드시 `is_text_banner: true`를 반환하십시오.
   - 실제 보도사진, 인물 증명사진, 삽화/만화/도표/제호 문양 등 비텍스트 시각 자산인 경우에만 `is_text_banner: false`를 반환하십시오.
2. **캡션 배제 타이트 경계(`tight_box_2d`) 및 캡션 원문(`caption_text`)**:
   - `is_text_banner: false`일 때, 해당 크롭 이미지 내부에서의 0~1000 정규화 좌표 `[ymin, xmin, ymax, xmax]`로 사진/그림의 실제 외곽 프레임만 타이트하게 지정하십시오.
   - 사진 바로 아래·옆·위에 인쇄된 캡션 텍스트(`▲ ...`, `▷ ... ◁`, `<사진설명:...>`)나 주변 기사 본문 활자는 `tight_box_2d`에서 100% 제외하고, 보이는 캡션 원문은 `caption_text`에 그대로 기록하십시오.
   - `description_ko`는 간결한 한국어 명사구로 작성하십시오."""


def _padded_crop_for_visual_refinement(
    image: Image.Image,
    box: Box,
) -> Tuple[Image.Image, Box]:
    bw = max(1.0, box.xmax - box.xmin)
    bh = max(1.0, box.ymax - box.ymin)
    pad_x = min(40.0, max(12.0, bw * 0.14))
    pad_top = min(45.0, max(12.0, bh * 0.16))
    pad_bot = min(90.0, max(24.0, bh * 0.30))

    crop_box = Box(
        ymin=round(max(0.0, box.ymin - pad_top), 2),
        xmin=round(max(0.0, box.xmin - pad_x), 2),
        ymax=round(min(1000.0, box.ymax + pad_bot), 2),
        xmax=round(min(1000.0, box.xmax + pad_x), 2),
    )
    w, h = image.size
    px = denormalize_box(crop_box, w, h, padding_ratio=0.0)
    cropped = image.crop(px)
    if max(cropped.size) > 1024:
        scale = 1024.0 / float(max(cropped.size))
        resized = cropped.resize(
            (max(1, int(round(cropped.width * scale))), max(1, int(round(cropped.height * scale)))),
            Image.Resampling.LANCZOS,
        )
        cropped.close()
        cropped = resized
    return cropped, crop_box


def _map_crop_box_to_page(tight_box_2d: List[int], crop_region: Box) -> Optional[Box]:
    if len(tight_box_2d) != 4:
        return None
    ty0, tx0, ty1, tx1 = tight_box_2d
    if ty1 <= ty0 or tx1 <= tx0:
        return None
    cw = crop_region.xmax - crop_region.xmin
    ch = crop_region.ymax - crop_region.ymin
    if cw <= 1.0 or ch <= 1.0:
        return None
    py0 = crop_region.ymin + (ty0 / 1000.0) * ch
    px0 = crop_region.xmin + (tx0 / 1000.0) * cw
    py1 = crop_region.ymin + (ty1 / 1000.0) * ch
    px1 = crop_region.xmin + (tx1 / 1000.0) * cw
    if (py1 - py0) < 8.0 or (px1 - px0) < 8.0:
        return None
    return Box(
        ymin=round(max(0.0, min(1000.0, py0)), 2),
        xmin=round(max(0.0, min(1000.0, px0)), 2),
        ymax=round(max(0.0, min(1000.0, py1)), 2),
        xmax=round(max(0.0, min(1000.0, px1)), 2),
    )


def _heuristic_refine_visuals(image: Image.Image, stage1a: V2Stage1AResult) -> V2Stage1AResult:
    """VLM 미사용(None/mock) 시 반전 배너 재분류 및 보수적 여백/캡션 트리밍 폴백."""
    owns_rgb = image.mode != "RGB"
    rgb_img = image.convert("RGB") if owns_rgb else image
    try:
        w, h = rgb_img.size
        updated_blocks: List[DetectedLayoutBlock] = []

        for blk in stage1a.blocks:
            is_vis = blk.label.lower() in VISUAL_CANDIDATE_LABELS
            if blk.suspected_banner and is_vis:
                updated_blocks.append(
                    blk.model_copy(update={"label": "doc_title", "suspected_banner": True})
                )
                continue

            if is_vis and blk.label.lower() == "image":
                l, t, r, b = denormalize_box(blk.box, w, h, padding_ratio=0.0)
                if (r - l) >= 60 and (b - t) >= 60:
                    # trim_visual_asset_borders 결과를 역산하지 않고 보수적 외곽 트리밍만 반영할 수도 있으나
                    # 기존 박스가 과도 축소되지 않도록 원본 박스 유지
                    sub = rgb_img.crop((l, t, r, b))
                    try:
                        trimmed = trim_visual_asset_borders(sub)
                        if trimmed is not sub:
                            trimmed.close()
                    finally:
                        sub.close()
                updated_blocks.append(blk)
            else:
                updated_blocks.append(blk)

        return stage1a.model_copy(update={"blocks": updated_blocks})
    finally:
        if owns_rgb:
            rgb_img.close()


async def refine_visual_assets_with_vlm(
    image: Image.Image,
    stage1a: V2Stage1AResult,
    client_pool: Any,
    model_id: str = QWEN4_MOE_FP8,
) -> Tuple[V2Stage1AResult, Dict[str, int]]:
    """VLM(Qwen4-35B-A3B / Qwen3.8-27B)으로 Stage 1-A 시각 후보(반전 배너 의심 포함)를 검증·재분류·타이트 크롭합니다."""
    total_usage = _empty_usage()
    candidates = [
        blk
        for blk in stage1a.blocks
        if blk.label.lower() in VISUAL_CANDIDATE_LABELS or blk.suspected_banner
    ]
    if not candidates:
        return stage1a, total_usage

    if client_pool is None or getattr(client_pool, "mock_mode", False):
        return _heuristic_refine_visuals(image, stage1a), total_usage

    owns_rgb = image.mode != "RGB"
    rgb_img = image.convert("RGB") if owns_rgb else image
    refinements: Dict[str, V2VisualRefinementItem] = {}
    crop_regions: Dict[str, Box] = {}

    try:
        batch_size = 6
        for i in range(0, len(candidates), batch_size):
            batch = candidates[i : i + batch_size]
            batch_imgs: List[Image.Image] = []
            meta_lines: List[Dict[str, Any]] = []
            try:
                for idx_in_batch, blk in enumerate(batch, start=1):
                    crop_img, crop_box = _padded_crop_for_visual_refinement(rgb_img, blk.box)
                    batch_imgs.append(crop_img)
                    crop_regions[blk.block_id] = crop_box
                    meta_lines.append(
                        {
                            "image_index": idx_in_batch,
                            "block_id": blk.block_id,
                            "initial_label": blk.label,
                            "suspected_banner": blk.suspected_banner,
                        }
                    )

                user_prompt = (
                    "아래 순서대로 첨부된 각 크롭 이미지를 검증하여 V2VisualRefinementResult JSON(`items`)으로 응답하십시오.\n"
                    f"후보 목록:\n{json.dumps(meta_lines, ensure_ascii=False, indent=2)}"
                )

                raw_json, usage = await client_pool.infer_multimodal_json(
                    model=model_id,
                    images=batch_imgs,
                    system_prompt=_VISUAL_REFINEMENT_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    response_schema=V2VisualRefinementResult,
                    temperature=0.0,
                    max_tokens=2048,
                )
                _accumulate_usage(total_usage, usage)
                parsed = parse_json_model(raw_json, V2VisualRefinementResult)
                for item in parsed.items:
                    refinements[item.block_id] = item
            except Exception as exc:
                logger.warning(f"[Stage1A-Part2] VLM 시각 검증 배치 실패, 휴리스틱 폴백 적용: {exc}")
                for blk in batch:
                    if blk.suspected_banner:
                        refinements[blk.block_id] = V2VisualRefinementItem(
                            block_id=blk.block_id,
                            is_text_banner=True,
                            asset_type="other",
                        )
            finally:
                for crop_im in batch_imgs:
                    try:
                        crop_im.close()
                    except Exception:
                        pass
    finally:
        if owns_rgb:
            rgb_img.close()

    updated_blocks: List[DetectedLayoutBlock] = []
    for blk in stage1a.blocks:
        item = refinements.get(blk.block_id)
        if item is None:
            updated_blocks.append(blk)
            continue

        if item.is_text_banner:
            updated_blocks.append(
                blk.model_copy(
                    update={
                        "label": "doc_title",
                        "suspected_banner": False,
                        "description_ko": item.description_ko or blk.description_ko,
                    }
                )
            )
            continue

        new_box = blk.box
        new_poly = blk.polygon
        if item.tight_box_2d is not None and blk.block_id in crop_regions:
            mapped = _map_crop_box_to_page(item.tight_box_2d, crop_regions[blk.block_id])
            if mapped is not None:
                new_box = mapped
                if blk.polygon:
                    old_w = max(1e-6, blk.box.xmax - blk.box.xmin)
                    old_h = max(1e-6, blk.box.ymax - blk.box.ymin)
                    old_area = max(1e-6, old_w * old_h)
                    new_w = max(0.0, new_box.xmax - new_box.xmin)
                    new_h = max(0.0, new_box.ymax - new_box.ymin)
                    new_area = max(0.0, new_w * new_h)
                    if (
                        new_h <= old_h * 0.88
                        or new_w <= old_w * 0.88
                        or new_area <= old_area * 0.88
                        or calculate_box_iou(new_box, blk.box) < 0.35
                    ):
                        new_poly = None
                    else:
                        new_poly = [
                            Point(
                                x=round(max(new_box.xmin, min(new_box.xmax, pt.x)), 2),
                                y=round(max(new_box.ymin, min(new_box.ymax, pt.y)), 2),
                            )
                            for pt in blk.polygon
                        ]

        new_label = "chart" if item.asset_type == "chart" else ("image" if blk.label == "image" else blk.label)
        updated_blocks.append(
            blk.model_copy(
                update={
                    "label": new_label,
                    "box": new_box,
                    "polygon": new_poly,
                    "suspected_banner": False,
                    "caption_hint": (item.caption_text or "").strip() or blk.caption_hint,
                    "asset_type_hint": item.asset_type,
                    "description_ko": item.description_ko or blk.description_ko,
                }
            )
        )

    return stage1a.model_copy(update={"blocks": updated_blocks}), total_usage


__all__ = [
    "DetectedLayoutBlock",
    "RuleLinesResult",
    "V2Stage1AResult",
    "V2VisualRefinementItem",
    "V2VisualRefinementResult",
    "PPDocLayoutV4Detector",
    "PPDocLayoutV3Detector",
    "detect_newspaper_rule_lines",
    "snap_boxes_to_rule_lines",
    "apply_class_aware_nms",
    "is_suspected_inverted_banner",
    "refine_visual_assets_with_vlm",
    "parse_json_model",
]
