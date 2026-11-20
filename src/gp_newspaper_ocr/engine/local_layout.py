"""로컬 GPU(DirectML/CUDA) 기반 DocLayout-YOLO ONNX 문서 레이아웃 검출기.

신문 지면 이미지 1장을 약 0.1초 내에 분석해 사진(`figure`), 캡션(`figure_caption`),
표(`table`), 제목(`title`), 본문(`plain text`) 영역의 정규화 좌표(0~1000)를 추출합니다.
VLM Stage-1A/1B 호출 시 참고 힌트를 제공하고, 사진 박스 하단에 캡션 글자가 침범한 경우
보수적으로 경계를 보정하는 데 사용합니다.
"""

from __future__ import annotations

import ast
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gp_newspaper_ocr.config import settings
from gp_newspaper_ocr.models.schemas import Box, ImageAsset

logger = logging.getLogger(__name__)

DEFAULT_LAYOUT_MODEL_URL = (
    "https://huggingface.co/wybxc/DocLayout-YOLO-DocStructBench-onnx/resolve/main/"
    "doclayout_yolo_docstructbench_imgsz1024.onnx"
)
DEFAULT_LAYOUT_MODEL_FILENAME = "doclayout_yolo_docstructbench_imgsz1024.onnx"

DOCSTRUCT_NAMES: Dict[int, str] = {
    0: "title",
    1: "plain text",
    2: "abandon",
    3: "figure",
    4: "figure_caption",
    5: "table",
    6: "table_caption",
    7: "table_footnote",
    8: "isolate_formula",
    9: "formula_caption",
}

_KO_LABELS: Dict[str, str] = {
    "title": "제목",
    "plain text": "본문",
    "figure": "사진/삽화",
    "figure_caption": "캡션",
    "table": "표",
    "table_caption": "표캡션",
    "abandon": "머리글/쪽수",
}


def default_layout_model_path() -> Path:
    custom = (getattr(settings, "local_layout_model_path", "") or "").strip()
    if custom:
        return Path(custom)
    return Path.home() / ".cache" / "gp_newspaper_ocr" / "models" / DEFAULT_LAYOUT_MODEL_FILENAME


@dataclass
class LayoutDetection:
    label: str
    confidence: float
    box: List[int]  # [ymin, xmin, ymax, xmax] in 0..1000 normalized coordinates


@dataclass
class LocalLayoutResult:
    provider: str = "unavailable"
    inference_ms: float = 0.0
    detections: List[LayoutDetection] = field(default_factory=list)
    summary_counts: Dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.provider not in {"disabled", "unavailable"}

    def by_label(self, label: str, min_conf: float = 0.0) -> List[LayoutDetection]:
        return [
            d
            for d in self.detections
            if d.label == label and d.confidence >= min_conf
        ]

    def format_prompt_hint(
        self,
        include_labels: Tuple[str, ...] = ("figure", "table", "figure_caption"),
        min_conf: float = 0.40,
        max_items: int = 12,
    ) -> str:
        """VLM Stage-1 프롬프트에 삽입할 간결한 레이아웃 힌트를 생성합니다."""
        if not self.ok or not self.detections:
            return ""

        counts = []
        for lbl in ("title", "plain text", "figure", "table", "figure_caption"):
            c = self.summary_counts.get(lbl, 0)
            if c > 0:
                counts.append(f"{_KO_LABELS.get(lbl, lbl)} {c}건")
        if not counts:
            return ""

        lines = [
            f"- 검출 요약: {', '.join(counts)}",
        ]
        added = 0
        for lbl in include_labels:
            items = [
                d
                for d in sorted(
                    self.by_label(lbl, min_conf=min_conf),
                    key=lambda x: x.confidence,
                    reverse=True,
                )
            ]
            if not items:
                continue
            rem = max(0, max_items - added)
            if rem <= 0:
                break
            picked = items[:rem]
            added += len(picked)
            coords = ", ".join(f"{d.box}({d.confidence:.2f})" for d in picked)
            lines.append(f"- {_KO_LABELS.get(lbl, lbl)}({lbl}) 후보: {coords}")

        return (
            "[로컬 GPU(DocLayout-YOLO) 사전 레이아웃 참고 힌트 (참고용 — 실제 이미지 인쇄 내용 우선)]\n"
            + "\n".join(lines)
        )


def preprocess_letterbox(
    image: Image.Image, target_size: int = 1024
) -> Tuple[np.ndarray, float, int, int, int, int]:
    """PIL 이미지를 DocLayout-YOLO ONNX 입력 텐서 (1, 3, H, W)로 전처리합니다."""
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    orig_w, orig_h = rgb.size
    gain = min(target_size / max(1, orig_h), target_size / max(1, orig_w))
    rw = max(1, int(round(orig_w * gain)))
    rh = max(1, int(round(orig_h * gain)))

    resized = rgb.resize((rw, rh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), (114, 114, 114))
    pad_x = (target_size - rw) // 2
    pad_y = (target_size - rh) // 2
    canvas.paste(resized, (pad_x, pad_y))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    chw = np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, ...])
    return chw, gain, pad_x, pad_y, orig_w, orig_h


def postprocess_detections(
    raw_preds: np.ndarray,
    gain: float,
    pad_x: int,
    pad_y: int,
    orig_w: int,
    orig_h: int,
    conf_threshold: float = 0.30,
    names: Optional[Dict[int, str]] = None,
) -> List[LayoutDetection]:
    """모델 원시 출력 [N, 6] (x1, y1, x2, y2, conf, cls)을 0~1000 정규화 박스로 변환합니다."""
    arr = np.asarray(raw_preds)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[1] < 6 or len(arr) == 0:
        return []

    label_map = names or DOCSTRUCT_NAMES
    filtered = arr[arr[:, 4] >= conf_threshold]
    dets: List[LayoutDetection] = []
    for row in filtered:
        x1, y1, x2, y2, conf, cls_id = row[:6]
        fx1 = max(0.0, min(float(orig_w), (float(x1) - pad_x) / gain))
        fy1 = max(0.0, min(float(orig_h), (float(y1) - pad_y) / gain))
        fx2 = max(0.0, min(float(orig_w), (float(x2) - pad_x) / gain))
        fy2 = max(0.0, min(float(orig_h), (float(y2) - pad_y) / gain))
        if fx2 <= fx1 + 1.0 or fy2 <= fy1 + 1.0:
            continue

        ymin = max(0, min(1000, int(round(fy1 / max(1, orig_h) * 1000))))
        xmin = max(0, min(1000, int(round(fx1 / max(1, orig_w) * 1000))))
        ymax = max(0, min(1000, int(round(fy2 / max(1, orig_h) * 1000))))
        xmax = max(0, min(1000, int(round(fx2 / max(1, orig_w) * 1000))))
        if ymax <= ymin or xmax <= xmin:
            continue

        lbl = label_map.get(int(cls_id), f"class_{int(cls_id)}")
        dets.append(
            LayoutDetection(
                label=lbl,
                confidence=round(float(conf), 4),
                box=[ymin, xmin, ymax, xmax],
            )
        )

    dets.sort(key=lambda d: d.confidence, reverse=True)
    return dets


def trim_visual_assets_by_captions(
    visual_assets: List[ImageAsset],
    detections: Sequence[LayoutDetection],
    min_caption_conf: float = 0.35,
) -> int:
    """로컬 레이아웃 검출기의 `figure_caption`이 VLM 사진 박스 하단을 침범한 경우 보수적으로 잘라냅니다.

    반환값: 보정된 ImageAsset 개수
    """
    captions = [
        d for d in detections
        if d.label == "figure_caption" and d.confidence >= min_caption_conf
    ]
    if not captions or not visual_assets:
        return 0

    adjusted = 0
    for va in visual_assets:
        if va.shape_type == "irregular" and va.polygon:
            continue
        b = va.box
        vw = max(1.0, b.xmax - b.xmin)
        vh = max(1.0, b.ymax - b.ymin)
        best_trim_y: Optional[float] = None
        for cap in captions:
            cy1, cx1, cy2, cx2 = cap.box
            # 캡션 가로 폭이 사진과 40% 이상 겹쳐야 동일 사진의 캡션으로 간주
            x_inter = max(0.0, min(b.xmax, cx2) - max(b.xmin, cx1))
            cw = max(1.0, cx2 - cx1)
            if x_inter / min(vw, cw) < 0.40:
                continue
            # 캡션 시작점(cy1)이 사진 중하단(60%~99.5%)에 있고 캡션 하단이 사진 하단 경계 부근인 경우 보정
            rel_y = (cy1 - b.ymin) / vh
            if 0.60 <= rel_y < 0.995 and cy1 < b.ymax and cy2 >= b.ymax - max(15.0, vh * 0.15):
                cand_ymax = float(max(b.ymin + 30.0, cy1 - 2.0))
                if cand_ymax < b.ymax and (best_trim_y is None or cand_ymax < best_trim_y):
                    best_trim_y = cand_ymax

        if best_trim_y is not None and (best_trim_y - b.ymin) >= 30.0:
            va.box = Box(ymin=b.ymin, xmin=b.xmin, ymax=best_trim_y, xmax=b.xmax)
            adjusted += 1

    return adjusted


def render_local_layout_overlay(
    image: Image.Image, result: LocalLayoutResult
) -> Image.Image:
    """로컬 레이아웃 검출 결과를 확인용 오버레이 이미지로 렌더링합니다."""
    out = (image if image.mode == "RGB" else image.convert("RGB")).copy()
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()
    w, h = out.size
    palette = {
        "figure": "#E11D48",
        "figure_caption": "#F59E0B",
        "table": "#7C3AED",
        "title": "#2563EB",
        "plain text": "#059669",
        "abandon": "#6B7280",
    }
    for det in result.detections:
        ymin, xmin, ymax, xmax = det.box
        x1, y1 = int(xmin / 1000.0 * w), int(ymin / 1000.0 * h)
        x2, y2 = int(xmax / 1000.0 * w), int(ymax / 1000.0 * h)
        color = palette.get(det.label, "#0EA5E9")
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        draw.text((x1 + 3, max(0, y1 - 12)), f"{det.label} {det.confidence:.2f}", fill=color, font=font)
    return out


class LocalLayoutDetector:
    """ONNX Runtime 기반 DocLayout-YOLO 레이아웃 검출기."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        conf_threshold: Optional[float] = None,
        auto_download: bool = False,
        session: Optional[Any] = None,
    ):
        self.model_path = Path(model_path) if model_path is not None else default_layout_model_path()
        self.conf_threshold = float(
            conf_threshold
            if conf_threshold is not None
            else getattr(settings, "local_layout_conf", 0.30)
        )
        self.auto_download = auto_download
        self._session = session
        self._input_name: Optional[str] = None
        self._target_size: int = 1024
        self._names: Dict[int, str] = dict(DOCSTRUCT_NAMES)
        self._provider: str = "unavailable"
        self._init_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._failed_reason: Optional[str] = None

    @property
    def is_available(self) -> bool:
        if self._session is not None:
            return True
        if self._failed_reason is not None:
            return False
        return self.model_path.exists() or self.auto_download

    @staticmethod
    def download_model(
        target_path: Optional[Path] = None,
        url: str = DEFAULT_LAYOUT_MODEL_URL,
        timeout: float = 120.0,
    ) -> Path:
        dest = Path(target_path) if target_path is not None else default_layout_model_path()
        if dest.exists() and dest.stat().st_size > 1_000_000:
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".onnx.part")
        with httpx.stream("GET", url, follow_redirects=True, timeout=timeout) as resp:
            resp.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in resp.iter_bytes(256 * 1024):
                    f.write(chunk)
        tmp.replace(dest)
        return dest

    def _ensure_session(self) -> Optional[Any]:
        if self._session is not None:
            if self._input_name is None and hasattr(self._session, "get_inputs"):
                inputs = self._session.get_inputs()
                self._input_name = inputs[0].name if inputs else "images"
                if hasattr(self._session, "get_providers"):
                    provs = self._session.get_providers()
                    self._provider = provs[0] if provs else "custom"
                else:
                    self._provider = "custom"
            return self._session

        with self._init_lock:
            if self._session is not None or self._failed_reason is not None:
                return self._session
            try:
                import onnxruntime as ort  # type: ignore

                if not self.model_path.exists():
                    if not self.auto_download:
                        return None
                    logger.info("[LocalLayout] DocLayout-YOLO ONNX 모델 다운로드 중 (~75MB)...")
                    self.download_model(self.model_path)

                avail = ort.get_available_providers()
                wanted = [
                    p
                    for p in ("DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")
                    if p in avail
                ] or ["CPUExecutionProvider"]

                sess = ort.InferenceSession(str(self.model_path), providers=wanted)
                inputs = sess.get_inputs()
                self._input_name = inputs[0].name if inputs else "images"
                meta = sess.get_modelmeta().custom_metadata_map or {}
                if "names" in meta:
                    parsed = ast.literal_eval(meta["names"])
                    if isinstance(parsed, dict):
                        self._names = {int(k): str(v) for k, v in parsed.items()}
                if "imgsz" in meta:
                    sz = ast.literal_eval(meta["imgsz"])
                    if isinstance(sz, (list, tuple)) and sz:
                        self._target_size = int(sz[0])
                active = sess.get_providers()
                self._provider = active[0] if active else "CPUExecutionProvider"
                self._session = sess
                logger.info(
                    f"[LocalLayout] DocLayout-YOLO 준비 완료 (provider={self._provider}, size={self._target_size})"
                )
            except Exception as exc:  # noqa: BLE001 - ONNX/GPU 부재 시 우아하게 폴백
                self._failed_reason = f"{type(exc).__name__}: {exc}"
                logger.warning(f"[LocalLayout] 비활성화 ({self._failed_reason})")
        return self._session

    def detect(
        self,
        image: Union[Image.Image, Path, str],
        conf_threshold: Optional[float] = None,
    ) -> LocalLayoutResult:
        """단일 신문 지면 이미지에서 레이아웃 영역을 검출합니다."""
        sess = self._ensure_session()
        if sess is None:
            return LocalLayoutResult(provider="unavailable")

        pil = (
            Image.open(image).convert("RGB")
            if isinstance(image, (str, Path))
            else (image if image.mode == "RGB" else image.convert("RGB"))
        )
        chw, gain, px, py, ow, oh = preprocess_letterbox(pil, target_size=self._target_size)
        eff_conf = float(conf_threshold if conf_threshold is not None else self.conf_threshold)

        t0 = time.perf_counter()
        with self._infer_lock:
            outputs = sess.run(None, {self._input_name or "images": chw})
        dt_ms = (time.perf_counter() - t0) * 1000.0

        dets = postprocess_detections(
            outputs[0],
            gain=gain,
            pad_x=px,
            pad_y=py,
            orig_w=ow,
            orig_h=oh,
            conf_threshold=eff_conf,
            names=self._names,
        )
        counts: Dict[str, int] = {}
        for d in dets:
            counts[d.label] = counts.get(d.label, 0) + 1

        return LocalLayoutResult(
            provider=self._provider,
            inference_ms=round(dt_ms, 1),
            detections=dets,
            summary_counts=counts,
        )


_singleton_lock = threading.Lock()
_singleton_detector: Optional[LocalLayoutDetector] = None


def get_local_layout_detector(auto_download: bool = False) -> LocalLayoutDetector:
    """스레드 안전한 싱글톤 LocalLayoutDetector를 반환합니다."""
    global _singleton_detector
    with _singleton_lock:
        if _singleton_detector is None:
            _singleton_detector = LocalLayoutDetector(auto_download=auto_download)
        elif auto_download and not _singleton_detector.auto_download:
            _singleton_detector.auto_download = True
        return _singleton_detector
