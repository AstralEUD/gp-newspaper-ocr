from __future__ import annotations

import io
from pathlib import Path
from typing import List, Union
from PIL import Image
import pypdfium2 as pdfium


def extract_pdf_to_images(
    pdf_input: Union[Path, str, bytes],
    output_dir: Path,
    file_stem: str = "doc",
    scale: float = 3.0,  # 기본 72 DPI * 3 = ~216 DPI (초고화질)
) -> List[Path]:
    """
    단일/다중 페이지 PDF 문서를 고해상도 지면 이미지(JPG) 목록으로 분할 렌더링합니다.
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
            page = doc[i]
            # scale=3.0 -> 300 DPI에 준하는 고화질 렌더링
            pil_image = page.render(scale=scale).to_pil()
            page_num = i + 1
            out_name = f"{stem}_p{page_num:02d}.jpg"
            out_path = output_dir / out_name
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
