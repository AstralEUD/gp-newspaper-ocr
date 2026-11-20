from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from gp_newspaper_ocr.engine.gemini_client import (
    GeminiVisionEngine,
    GroundedArticleBox,
    GroundedSegmentBox,
    GroundedVisualItem,
    Stage1LayoutBoxes,
    Stage1VisualBoxes,
    Stage2ArticleText,
    Stage2PageTranscription,
)
from gp_newspaper_ocr.engine.local_layout import (
    LayoutDetection,
    LocalLayoutDetector,
    LocalLayoutResult,
    postprocess_detections,
    preprocess_letterbox,
    render_local_layout_overlay,
    trim_visual_assets_by_captions,
)
from gp_newspaper_ocr.models.schemas import Box, ImageAsset, Point


def test_letterbox_preprocess_and_postprocess_roundtrip():
    img = Image.new("RGB", (2000, 1000), (240, 240, 240))
    chw, gain, px, py, ow, oh = preprocess_letterbox(img, target_size=1024)
    assert chw.shape == (1, 3, 1024, 1024)
    assert (ow, oh) == (2000, 1000)
    # 2000x1000 -> gain = 1024/2000 = 0.512, rw=1024, rh=512, pad_y=256
    assert px == 0 and py == 256

    # 원본 좌표 [xmin=200, ymin=100, xmax=1200, ymax=600] -> letterbox 좌표 역변환 검증
    x1, y1 = 200 * gain + px, 100 * gain + py
    x2, y2 = 1200 * gain + px, 600 * gain + py
    preds = np.array(
        [
            [x1, y1, x2, y2, 0.92, 3],  # figure
            [0, 0, 10, 10, 0.10, 1],    # threshold 미만 무시
        ],
        dtype=np.float32,
    )
    dets = postprocess_detections(preds, gain=gain, pad_x=px, pad_y=py, orig_w=ow, orig_h=oh, conf_threshold=0.30)
    assert len(dets) == 1
    assert dets[0].label == "figure"
    # [ymin=100/1000=100, xmin=200/2000=100, ymax=600/1000=600, xmax=1200/2000=600]
    assert dets[0].box == [100, 100, 600, 600]


def test_local_layout_detector_and_caption_trim():
    class FakeOrtSession:
        def get_inputs(self):
            return [SimpleNamespace(name="images")]

        def get_providers(self):
            return ["DmlExecutionProvider"]

        def run(self, _, feed):
            assert "images" in feed
            # 1024x1024 정사각 이미지 기준 (gain=1.024, pad=0): figure + figure_caption
            preds = np.array(
                [
                    [102.4, 102.4, 512.0, 512.0, 0.88, 3],
                    [110.0, 460.0, 500.0, 505.0, 0.65, 4],  # figure_caption inside bottom of figure
                ],
                dtype=np.float32,
            )[None, ...]
            return [preds]

    det = LocalLayoutDetector(conf_threshold=0.30, session=FakeOrtSession())
    img = Image.new("RGB", (1000, 1000), (255, 255, 255))
    res = det.detect(img)
    assert res.ok and res.provider == "DmlExecutionProvider"
    assert res.summary_counts == {"figure": 1, "figure_caption": 1}
    hint = res.format_prompt_hint()
    assert "사진/삽화" in hint and "캡션" in hint

    # 오버레이 렌더링 테스트
    ov = render_local_layout_overlay(img, res)
    assert ov.size == (1000, 1000)

    # trim_visual_assets_by_captions 테스트: 사진 하단 캡션 침범 트리밍 + polygon 예외 보호
    rect_va = ImageAsset(id="img_01", asset_type="photo", box=Box(ymin=100, xmin=100, ymax=500, xmax=500))
    poly_va = ImageAsset(
        id="img_02",
        asset_type="illustration",
        shape_type="irregular",
        polygon=[Point(x=100, y=100), Point(x=500, y=100), Point(x=500, y=500)],
        box=Box(ymin=100, xmin=100, ymax=500, xmax=500),
    )
    adjusted = trim_visual_assets_by_captions([rect_va, poly_va], res.detections)
    assert adjusted == 1
    assert rect_va.box.ymax < 460  # 캡션 시작점(약 449) 직전으로 절단됨
    assert poly_va.box.ymax == 500  # irregular 누끼는 건드리지 않음


def test_gemini_engine_integrates_local_layout_hint_and_caption_trim():
    det_res = LocalLayoutResult(
        provider="DmlExecutionProvider",
        inference_ms=42.0,
        summary_counts={"figure": 1, "figure_caption": 1},
        detections=[
            LayoutDetection(label="figure", confidence=0.91, box=[100, 100, 440, 500]),
            LayoutDetection(label="figure_caption", confidence=0.72, box=[440, 110, 480, 490]),
        ],
    )

    class StubDetector:
        is_available = True

        def detect(self, image):
            return det_res

    engine = GeminiVisionEngine(
        api_key="MOCK",
        model_name="mock",
        mock_mode=True,
        enable_local_layout_hint=True,
        local_layout_detector=StubDetector(),
    )
    # mock_mode는 건너뛰고 실제 연동 헬퍼 및 Stage-2 최종 병합 트리밍 검증
    engine.mock_mode = False
    img = Image.new("RGB", (800, 1000), (255, 255, 255))
    got = engine._run_local_layout_detection(img)
    assert got is det_res

    s1_l = Stage1LayoutBoxes(
        articles=[GroundedArticleBox(id="art_01", headline="제목", segments=[GroundedSegmentBox(seq=1, box_2d=[50, 50, 300, 400])])]
    )
    s1_v = Stage1VisualBoxes(
        items=[GroundedVisualItem(id="img_01", asset_type="photo", box_2d=[100, 100, 475, 500], caption="▲ 사진 설명")]
    )
    s2 = Stage2PageTranscription(
        articles=[Stage2ArticleText(id="art_01", body_text="본문 테스트", attached_image_ids=["img_01"])]
    )
    merged = engine._finalize_two_stage_result(
        img, s1_l, s1_v, s2, usage={"total_tokens": 10}, local_layout_res=got
    )
    assert merged.visual_assets[0].box.ymax == 438.0  # caption 시작점 440 - 2


def test_real_doclayout_yolo_smoke_if_cached(tmp_path: Path):
    """이미 캐시된 DocLayout-YOLO ONNX 모델이 있으면 실제 이미지 추론 스모크 테스트를 수행합니다."""
    from gp_newspaper_ocr.engine.local_layout import default_layout_model_path

    if not default_layout_model_path().exists():
        pytest.skip("DocLayout-YOLO ONNX model not cached locally")
    det = LocalLayoutDetector(auto_download=False)
    res = det.detect(Image.new("RGB", (1024, 1400), (245, 245, 240)))
    assert res.ok
    assert res.provider in {"DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"}
    assert res.inference_ms >= 0.0
