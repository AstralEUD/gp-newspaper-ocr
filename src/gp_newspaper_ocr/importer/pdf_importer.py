from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass
from typing import List, Union, Optional, Tuple, Dict, Any
from PIL import Image
import pypdfium2 as pdfium

import io
import logging

from gp_newspaper_ocr.models.schemas import Box

logger = logging.getLogger(__name__)


@dataclass
class EmbeddedPDFImage:
    """PDF 내부에 임베딩된 원본 이미지 정보"""
    index: int
    box: Box  # 정규화된 0~1000 사각형 좌표 (회전된 페이지 렌더링 좌표계와 일치)
    size: Tuple[int, int]  # 원본 픽셀 크기 (width, height)
    area_ratio: float  # 지면 전체 면적 대비 비율 (0.0~1.0)
    is_full_page: bool  # 지면 전체 스캔 이미지 여부 (area_ratio > 0.80)
    image: Image.Image  # 원본 무손실 PIL Image 객체
    raw_bytes: Optional[bytes] = None  # 재인코딩 없는 원본 스트림 바이트 (JPEG/DCTDecode 등)
    raw_format: Optional[str] = None  # 원본 스트림 포맷 ("JPEG", "PNG" 등)


@dataclass
class PDFPageProbeResult:
    """PDF 단일 페이지 구조 및 품질 정밀 사전 진단 결과"""
    page_num: int
    page_size_pt: Tuple[float, float]
    is_scanned_page: bool
    has_digital_text: bool
    char_count: int
    extracted_text: Optional[str]
    embedded_images: List[EmbeddedPDFImage]


def is_clean_extracted_text(text: str) -> bool:
    """
    PDF 텍스트 레이어에서 추출된 문자열이 깨진 CID/PUA 폰트 인코딩 없이
    실제 판독 가능한 정상 텍스트인지 검증합니다.
    """
    if not text:
        return False
    stripped = text.strip()
    if len(stripped) < 20:
        return False

    non_ws = [c for c in stripped if not c.isspace()]
    if not non_ws:
        return False

    total = len(non_ws)
    corrupt_count = 0
    readable_count = 0
    for ch in non_ws:
        cp = ord(ch)
        if ch == "\ufffd" or (0xE000 <= cp <= 0xF8FF) or (cp < 32):
            corrupt_count += 1
        elif (
            ("\uac00" <= ch <= "\ud7af")
            or ("\u1100" <= ch <= "\u11ff")
            or ("\u3130" <= ch <= "\u318f")
            or ("\u3400" <= ch <= "\u4dbf")
            or ("\u4e00" <= ch <= "\u9fff")
            or ("\uf900" <= ch <= "\ufaff")
            or ch.isalnum()
            or ch in ".,!?;:'\"()[]{}%-~·…/「」『』<>〈〉《》"
        ):
            readable_count += 1

    if (corrupt_count / total) >= 0.05:
        return False
    return (readable_count / total) >= 0.55


def extract_pdf_box_text(
    page: pdfium.PdfPage,
    box: Box,
) -> str:
    """
    0~1000 정규화 Box 좌표에 해당하는 PDF 영역의 원본 디지털 텍스트를 추출합니다.
    페이지 회전(/Rotate)을 자동으로 고려하여 PDF 캔버스 단위 좌표로 역변환합니다.
    """
    try:
        mb = page.get_mediabox()
        w0 = abs(mb[2] - mb[0])
        h0 = abs(mb[3] - mb[1])
        rot = int(page.get_rotation()) % 360

        # 0~1000 정규화 좌표를 렌더링 공간 좌표로 변환
        if rot in (90, 270):
            w_rend, h_rend = h0, w0
        else:
            w_rend, h_rend = w0, h0

        x_min_rend = (box.xmin / 1000.0) * w_rend
        x_max_rend = (box.xmax / 1000.0) * w_rend
        y_min_rend = (box.ymin / 1000.0) * h_rend
        y_max_rend = (box.ymax / 1000.0) * h_rend

        # 렌더링 공간 좌표를 unrotated PDF 캔버스(left, bottom, right, top)로 역변환
        if rot == 90:
            l = y_min_rend
            r = y_max_rend
            b = x_min_rend
            t = x_max_rend
        elif rot == 180:
            l = w0 - x_max_rend
            r = w0 - x_min_rend
            b = y_min_rend
            t = y_max_rend
        elif rot == 270:
            l = w0 - y_max_rend
            r = w0 - y_min_rend
            b = h0 - x_max_rend
            t = h0 - x_min_rend
        else:
            l = x_min_rend
            r = x_max_rend
            b = h0 - y_max_rend
            t = h0 - y_min_rend

        tp = page.get_textpage()
        try:
            text = tp.get_text_bounded(left=l, bottom=b, right=r, top=t)
            return text.strip() if text else ""
        finally:
            tp.close()
    except Exception as e:
        logger.debug(f"PDF bounded text extraction skipped: {e}")
        return ""


def probe_pdf_page(
    pdf_input: Union[Path, str, bytes, pdfium.PdfDocument],
    page_idx: int = 0,
    scale: float = 3.0,
) -> Tuple[PDFPageProbeResult, Image.Image]:
    """
    PDF 페이지의 구조(텍스트 레이어 여부, 내장 원본 이미지)를 정밀 진단하고,
    최적의 베이스 지면 이미지(스캔본 원본 스트림 우선, 필요 시 고해상도 렌더링)를 반환합니다.
    """
    should_close_doc = False
    if isinstance(pdf_input, pdfium.PdfDocument):
        doc = pdf_input
    elif isinstance(pdf_input, (str, Path)):
        doc = pdfium.PdfDocument(str(pdf_input))
        should_close_doc = True
    else:
        doc = pdfium.PdfDocument(pdf_input)
        should_close_doc = True

    try:
        if len(doc) == 1 and page_idx > 0:
            logger.info(f"단일 페이지 PDF에서 요청된 page_idx={page_idx}를 0(첫 페이지)으로 자동 조정합니다.")
            page_idx = 0
        elif page_idx < 0 or page_idx >= len(doc):
            raise IndexError(f"PDF 페이지 번호 범위 초과: {page_idx} (총 {len(doc)}페이지)")

        page = doc[page_idx]
        w_pt, h_pt = page.get_size()
        rotation = page.get_rotation()
        norm_rot = int(rotation) % 360

        mb = page.get_mediabox()
        w0 = abs(mb[2] - mb[0])
        h0 = abs(mb[3] - mb[1])
        total_area = w0 * h0

        # 1. 텍스트 레이어 프로브
        tp = page.get_textpage()
        try:
            char_count = tp.count_chars()
            extracted_text = tp.get_text_range() if char_count > 0 else ""
        finally:
            tp.close()

        has_digital_text = char_count >= 50

        # 2. 내장 원본 이미지 프로브
        embedded_images: List[EmbeddedPDFImage] = []
        full_page_scan_img: Optional[Image.Image] = None

        for obj_idx, obj in enumerate(page.get_objects()):
            if isinstance(obj, pdfium.PdfImage):
                try:
                    # 2-A. 복합 변환 행렬(회전·반전) 또는 알파 마스크 존재 시 렌더링 모드 활용
                    needs_render = False
                    try:
                        mat = obj.get_matrix()
                        if hasattr(mat, "b") and (abs(mat.b) > 1e-3 or abs(mat.c) > 1e-3 or mat.a < 0 or mat.d < 0):
                            needs_render = True
                    except Exception:
                        pass

                    if needs_render:
                        bmp = obj.get_bitmap(render=True, scale_to_original=True)
                    else:
                        bmp = obj.get_bitmap(scale_to_original=True)

                    pil_img = bmp.to_pil()
                    if pil_img.width < 30 or pil_img.height < 30:
                        continue

                    # 2-B. 원본 DCTDecode(JPEG) 바이트 무손실 직접 추출 시도
                    # 주의: 복합 변환 행렬(회전·반전 등 needs_render=True) 또는 CMYK/YCCK 인코딩 JPEG는
                    # 뷰어 왜곡·색반전이 발생하므로, 무변환(not needs_render) sRGB/L JPEG인 경우에만 raw_bytes를 사용합니다.
                    raw_bytes = None
                    raw_format = None
                    if not needs_render:
                        try:
                            filters = obj.get_filters()
                            if "DCTDecode" in filters:
                                buf = io.BytesIO()
                                obj.extract(buf)
                                val = buf.getvalue()
                                if val and val.startswith(b"\xff\xd8"):  # JPEG magic bytes
                                    with Image.open(io.BytesIO(val)) as check_im:
                                        if check_im.mode in ("RGB", "L"):
                                            raw_bytes = val
                                            raw_format = "JPEG"
                        except Exception:
                            pass

                    l, b, r, t = obj.get_bounds()
                    obj_w = max(0.0, r - l)
                    obj_h = max(0.0, t - b)
                    area_ratio = (obj_w * obj_h) / total_area if total_area > 0 else 0.0

                    # 2-C. 페이지 회전(/Rotate)을 반영하여 0~1000 렌더링 이미지 좌표계로 정밀 변환
                    if norm_rot == 90:
                        x_min_rend = b
                        x_max_rend = t
                        y_min_rend = l
                        y_max_rend = r
                        w_rend, h_rend = h0, w0
                    elif norm_rot == 180:
                        x_min_rend = w0 - r
                        x_max_rend = w0 - l
                        y_min_rend = b
                        y_max_rend = t
                        w_rend, h_rend = w0, h0
                    elif norm_rot == 270:
                        x_min_rend = h0 - t
                        x_max_rend = h0 - b
                        y_min_rend = w0 - r
                        y_max_rend = w0 - l
                        w_rend, h_rend = h0, w0
                    else:
                        x_min_rend = l
                        x_max_rend = r
                        y_min_rend = h0 - t
                        y_max_rend = h0 - b
                        w_rend, h_rend = w0, h0

                    ymin = max(0.0, min(1000.0, (y_min_rend / h_rend) * 1000.0))
                    xmin = max(0.0, min(1000.0, (x_min_rend / w_rend) * 1000.0))
                    ymax = max(0.0, min(1000.0, (y_max_rend / h_rend) * 1000.0))
                    xmax = max(0.0, min(1000.0, (x_max_rend / w_rend) * 1000.0))
                    box = Box(ymin=ymin, xmin=xmin, ymax=ymax, xmax=xmax)

                    is_full_page = (area_ratio >= 0.80 and pil_img.width >= 800 and pil_img.height >= 800)
                    if is_full_page and full_page_scan_img is None:
                        # 회전 플래그 보정
                        if rotation != 0:
                            full_page_scan_img = pil_img.rotate(-rotation, expand=True)
                        else:
                            full_page_scan_img = pil_img

                    emb = EmbeddedPDFImage(
                        index=obj_idx,
                        box=box,
                        size=pil_img.size,
                        area_ratio=area_ratio,
                        is_full_page=is_full_page,
                        image=pil_img,
                        raw_bytes=raw_bytes,
                        raw_format=raw_format,
                    )
                    embedded_images.append(emb)
                except Exception as ex:
                    logger.debug(f"Failed to probe PDF image object {obj_idx}: {ex}")
                    continue

        is_scanned_page = full_page_scan_img is not None

        # 3. 최적의 베이스 지면 이미지 결정
        if is_scanned_page and full_page_scan_img is not None:
            base_image = full_page_scan_img.convert("RGB")
        else:
            base_image = page.render(scale=scale).to_pil().convert("RGB")

        # 개별 사진 에셋 매칭용 목록: 전면 스캔 배경 이미지는 제외하고 개별 임베드 사진들만 유지
        individual_images = [e for e in embedded_images if not e.is_full_page]

        probe_result = PDFPageProbeResult(
            page_num=page_idx + 1,
            page_size_pt=(w_pt, h_pt),
            is_scanned_page=is_scanned_page,
            has_digital_text=has_digital_text,
            char_count=char_count,
            extracted_text=extracted_text,
            embedded_images=individual_images,
        )

        return probe_result, base_image
    finally:
        if should_close_doc:
            doc.close()


def extract_pdf_embedded_images(
    pdf_input: Union[Path, str, bytes, pdfium.PdfDocument],
    page_idx: int = 0,
) -> List[EmbeddedPDFImage]:
    """PDF 특정 페이지에서 개별 임베딩된 원본 사진/시각 자산 목록만을 추출합니다."""
    probe, _ = probe_pdf_page(pdf_input, page_idx=page_idx)
    return probe.embedded_images


def extract_pdf_to_images(
    pdf_input: Union[Path, str, bytes],
    output_dir: Path,
    file_stem: str = "doc",
    scale: float = 3.0,  # 기본 72 DPI * 3 = ~216 DPI (초고화질)
) -> List[Path]:
    """
    단일/다중 페이지 PDF 문서를 고해상도 지면 이미지(JPG) 목록으로 분할 저장합니다.
    (스캔 전면 원본 이미지가 존재할 경우 무손실 원본을 우선 추출)
    문서 핸들을 재사용하여 반복 I/O 오버헤드를 방지합니다.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(pdf_input, (str, Path)):
        doc = pdfium.PdfDocument(str(pdf_input))
        stem = Path(pdf_input).stem
    else:
        doc = pdfium.PdfDocument(pdf_input)
        stem = file_stem

    extracted_images: List[Path] = []
    try:
        total_pages = len(doc)
        for i in range(total_pages):
            page_num = i + 1
            out_name = f"{stem}_p{page_num:02d}.jpg"
            out_path = output_dir / out_name

            # 열려있는 doc 핸들을 직접 전달하여 불필요한 반복 open/close 방지
            probe, pil_image = probe_pdf_page(doc, page_idx=i, scale=scale)
            pil_image.save(out_path, format="JPEG", quality=95)
            extracted_images.append(out_path)
    finally:
        doc.close()

    return extracted_images




def import_newspaper_document(
    file_path: Path,
    output_dir: Path,
) -> List[Path]:
    """
    PDF, TIFF, 또는 일반 이미지(JPG/PNG) 파일을 받아 처리 가능한 개별 지면 이미지 경로 목록으로 변환/저장합니다.
    """
    file_path = Path(file_path)
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        return extract_pdf_to_images(file_path, output_dir, file_stem=file_path.stem)
    elif suffix in {".tif", ".tiff"}:
        # 멀티프레임 TIFF 처리
        output_dir.mkdir(parents=True, exist_ok=True)
        extracted: List[Path] = []
        with Image.open(file_path) as img:
            frame_idx = 0
            while True:
                try:
                    img.seek(frame_idx)
                    out_path = output_dir / f"{file_path.stem}_p{frame_idx + 1:02d}.jpg"
                    img.convert("RGB").save(out_path, format="JPEG", quality=95)
                    extracted.append(out_path)
                    frame_idx += 1
                except EOFError:
                    break
        return extracted
    elif suffix in {".jpg", ".jpeg", ".png"}:
        # 단일 이미지인 경우 대상 폴더에 복사 또는 반환
        return [file_path]
    else:
        raise ValueError(f"지원하지 않는 문서 포맷: {suffix}")
