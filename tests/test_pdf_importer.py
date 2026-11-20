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


def test_probe_pdf_page_digital_and_embedded_images(tmp_path: Path):
    from PIL import Image
    from gp_newspaper_ocr.importer.pdf_importer import probe_pdf_page, extract_pdf_embedded_images

    # 임베드할 사진 생성
    photo_p = tmp_path / "photo.png"
    photo_img = Image.new("RGB", (160, 100), color="blue")
    photo_img.save(photo_p)

    # 텍스트 + 사진이 함께 있는 디지털 조판 PDF 생성
    pdf_p = tmp_path / "digital_issue.pdf"
    c = canvas.Canvas(str(pdf_p), pagesize=(400, 600))
    c.drawString(50, 550, "디지털 조판 대학신문 테스트 헤드라인 텍스트입니다. " * 3)
    c.drawImage(str(photo_p), 50, 350, width=160, height=100)
    c.save()

    probe, base_img = probe_pdf_page(pdf_p, page_idx=0)

    assert probe.page_num == 1
    assert probe.has_digital_text is True
    assert probe.char_count > 50
    assert probe.is_scanned_page is False
    assert len(probe.embedded_images) == 1

    emb = probe.embedded_images[0]
    assert emb.size == (160, 100)
    assert emb.box.ymin > 0.0
    assert emb.box.ymax > emb.box.ymin
    assert emb.image.size == (160, 100)

    # extract_pdf_embedded_images 헬퍼 함수 검증
    emb_list = extract_pdf_embedded_images(pdf_p, page_idx=0)
    assert len(emb_list) == 1
    assert emb_list[0].size == (160, 100)


def test_probe_pdf_page_scanned_archive(tmp_path: Path):
    from PIL import Image
    from gp_newspaper_ocr.importer.pdf_importer import probe_pdf_page

    # 전면 스캔본 이미지 생성 (예: 1000x1500)
    scan_p = tmp_path / "scanned_page.pdf"
    scan_raw = Image.new("RGB", (1000, 1500), color=(240, 240, 240))
    scan_raw.save(scan_p, format="PDF")

    probe, base_img = probe_pdf_page(scan_p, page_idx=0)

    assert probe.is_scanned_page is True
    assert probe.has_digital_text is False
    # 원본 스캔본 무손실 해상도 직접 보존 검증
    assert base_img.size == (1000, 1500)


def test_probe_pdf_raw_bytes_and_rotation_and_bounded_text(tmp_path: Path):
    from PIL import Image
    import pypdfium2 as pdfium
    from gp_newspaper_ocr.importer.pdf_importer import (
        probe_pdf_page,
        extract_pdf_box_text,
    )
    from gp_newspaper_ocr.models.schemas import Box

    # 1. JPEG 이미지 생성 및 PDF 삽입
    jpeg_p = tmp_path / "photo.jpg"
    Image.new("RGB", (120, 80), color=(10, 80, 200)).save(jpeg_p, "JPEG")

    pdf_p = tmp_path / "rotated_issue.pdf"
    c = canvas.Canvas(str(pdf_p), pagesize=(400, 600))
    c.drawString(50, 500, "Headline 123 Testing")
    c.drawImage(str(jpeg_p), 50, 300, width=120, height=80)
    c.save()

    # 페이지를 90도 회전시킴
    doc = pdfium.PdfDocument(str(pdf_p))
    page = doc[0]
    page.set_rotation(90)
    doc.save(str(pdf_p))
    doc.close()

    # 회전된 PDF 프로브
    probe, rendered_img = probe_pdf_page(pdf_p, page_idx=0)
    assert probe.page_num == 1
    assert len(probe.embedded_images) == 1

    emb = probe.embedded_images[0]
    # JPEG 원본 스트림 바이트가 무손실 직접 보존되었는지 검증
    assert emb.raw_bytes is not None
    assert emb.raw_bytes.startswith(b"\xff\xd8")
    assert emb.raw_format == "JPEG"

    # 90도 회전 시 렌더링 이미지 좌표계와 일치하는지 검증
    # 90도 회전 후 렌더링 크기는 (600*3, 400*3) = (1800, 1200) (기본 scale=3.0)
    assert rendered_img.size == (1800, 1200)
    # 회전 보정된 box 좌표 (xmin, ymin > 0)
    assert emb.box.xmin > 0.0 and emb.box.ymin > 0.0

    # 2. extract_pdf_box_text 검증
    doc = pdfium.PdfDocument(str(pdf_p))
    # 텍스트 영역을 커버하는 Box (0..1000)
    # unrotated: (50, 500) -> 90도 회전 시 x_rend ~ 500, y_rend covers 50..350 (0..1000 normalized)
    text_box = Box(ymin=0.0, xmin=700.0, ymax=1000.0, xmax=1000.0)
    extracted = extract_pdf_box_text(doc[0], text_box)
    assert "Headline 123" in extracted
    doc.close()


def test_probe_pdf_page_clamping_for_single_page(tmp_path: Path):
    from gp_newspaper_ocr.importer.pdf_importer import probe_pdf_page

    pdf_p = tmp_path / "2.PDF"
    create_dummy_pdf(pdf_p, num_pages=1)

    # 1페이지뿐인 PDF에 page_idx=5를 전달해도 0으로 자동 클램핑되어 예외 없이 동작해야 함
    probe, img = probe_pdf_page(pdf_p, page_idx=5)
    assert probe is not None
    assert probe.page_num == 1
    assert img.size[0] > 0


def test_is_clean_extracted_text():
    from gp_newspaper_ocr.importer.pdf_importer import is_clean_extracted_text

    clean = "1988년 국립경국대학교 신문사 창간 기념 학술 심포지엄이 본관 대강당에서 개최되었다."
    assert is_clean_extracted_text(clean) is True

    # PUA(Private Use Area) 깨진 CID 폰트 텍스트
    corrupted_pua = "\ue001\ue002\ue003\ue004\ue005\ue006\ue007\ue008" * 5
    assert is_clean_extracted_text(corrupted_pua) is False

    # 너무 짧은 텍스트
    assert is_clean_extracted_text("짧은 글") is False




