import pytest
from pathlib import Path
from reportlab.pdfgen import canvas

from gp_newspaper_ocr.importer.pdf_importer import (
    extract_pdf_to_images,
    import_newspaper_document,
)


def create_dummy_pdf(pdf_path: Path, num_pages: int = 2) -> Path:
    """테스트용 다중 페이지 PDF 문서를 생성합니다."""
    c = canvas.Canvas(str(pdf_path))
    for i in range(num_pages):
        c.drawString(100, 750, f"대학신문 테스트 지면 {i + 1}면")
        c.drawString(100, 700, "본문 내용 텍스트입니다.")
        c.showPage()
    c.save()
    return pdf_path


def test_pdf_extraction_to_images(tmp_path: Path):
    pdf_path = tmp_path / "issue_150.pdf"
    create_dummy_pdf(pdf_path, num_pages=2)

    out_dir = tmp_path / "extracted_pages"
    images = extract_pdf_to_images(pdf_path, out_dir, file_stem="issue_150")

    assert len(images) == 2
    assert images[0].name == "issue_150_p01.jpg"
    assert images[1].name == "issue_150_p02.jpg"
    assert images[0].exists()
    assert images[1].exists()


def test_import_newspaper_document_dispatcher(tmp_path: Path):
    # PDF 테스트
    pdf_p = tmp_path / "test_doc.pdf"
    create_dummy_pdf(pdf_p, num_pages=1)
    res_pdf = import_newspaper_document(pdf_p, tmp_path / "pdf_out")
    assert len(res_pdf) == 1
    assert res_pdf[0].suffix == ".jpg"

    # 일반 JPG 테스트
    jpg_p = tmp_path / "scan.jpg"
    jpg_p.touch()
    res_jpg = import_newspaper_document(jpg_p, tmp_path / "jpg_out")
    assert res_jpg == [jpg_p]
