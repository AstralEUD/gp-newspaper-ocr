import pytest
from pathlib import Path
from PIL import Image

from gp_newspaper_ocr.orchestrator.db import CheckpointDatabase
from gp_newspaper_ocr.orchestrator.scanner import scan_and_analyze_directory, compute_fast_file_hash


def test_scanner_and_deduplication(tmp_path: Path):
    db_file = tmp_path / "test_state.sqlite"
    db = CheckpointDatabase(db_file)

    input_dir = tmp_path / "input"
    input_dir.mkdir()

    # 1. 파일 2개 생성 (동일 내용의 중복 파일)
    f1 = input_dir / "1994.10.18_p01.jpg"
    f2 = input_dir / "copy_of_1994.10.18_p01.jpg"
    f3 = input_dir / "1994.10.18_p02.jpg"

    content = b"fake image bytes content for newspaper test"
    f1.write_bytes(content)
    f2.write_bytes(content)  # 내용 동일 (중복)
    f3.write_bytes(b"distinct image bytes for page 2")

    # DB에 f1 등록 및 완료 처리
    db.register_files([f1])
    db.set_task_status("1994.10.18_p01", status="completed", issue_date="1994-10-18", page_num=1)

    # 스캔 수행
    summary = scan_and_analyze_directory(input_dir, db)

    assert summary.total_files_count == 3
    # f1은 registered
    assert any(x.file_name == f1.name for x in summary.registered_files)
    # f2는 f1과 내용 동일하므로 duplicate
    assert any(x.file_name == f2.name for x in summary.duplicate_files)
    # f3은 신규 new
    assert any(x.file_name == f3.name for x in summary.new_files)
    assert summary.new_files_count == 1


def test_db_deduplicate_tasks(tmp_path: Path):
    from gp_newspaper_ocr.orchestrator.db import make_task_id
    db_file = tmp_path / "test_dedup.sqlite"
    db = CheckpointDatabase(db_file)

    p1 = tmp_path / "page_01.jpg"
    p2 = tmp_path / "page_02.jpg"
    p1.touch()
    p2.touch()

    db.register_files([p1, p2])

    # p1을 완료로 변경
    t1_id = make_task_id(p1)
    db.set_task_status(t1_id, status="completed", issue_date="1994-10-18", page_num=1)

    # 중복 pending 등록 시뮬레이션 (동일 issue_date, page_num)
    with db._connection() as conn:
        conn.execute(
            "INSERT INTO page_tasks (task_id, file_path, issue_date, page_num, status, created_at, updated_at) "
            "VALUES ('dup_page_01', 'dup/path.jpg', '1994-10-18', 1, 'pending', '2026-01-01', '2026-01-01')"
        )
        conn.commit()

    stats_before = db.get_stats()
    assert stats_before["total"] == 3

    # 중복 제거 실행
    res = db.deduplicate_tasks()
    assert res["deleted_count"] >= 1

    stats_after = db.get_stats()
    assert stats_after["total"] == 2


@pytest.mark.anyio
async def test_auto_dedup_and_batch_orchestrator(tmp_path: Path, monkeypatch):
    from gp_newspaper_ocr.orchestrator.batch_runner import BatchOrchestrator
    from gp_newspaper_ocr.engine.gemini_client import GeminiVisionEngine
    from gp_newspaper_ocr.config import settings

    out_dir = tmp_path / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "dataset_output_dir", out_dir)

    db_file = tmp_path / "auto_test.sqlite"
    db = CheckpointDatabase(db_file)

    f1 = tmp_path / "issue_p1.jpg"
    f2 = tmp_path / "issue_p1_copy.jpg"
    img = Image.new("RGB", (100, 100), color=(255, 255, 255))
    img.save(f1, format="JPEG")
    f2.write_bytes(f1.read_bytes())

    # 1. f1 등록
    reg1 = db.register_files([f1], auto_dedup=True)
    assert reg1 == 1

    # 2. 동일한 해시를 가진 f2 등록 시도 -> 자동 제외 (reg2 == 0)
    reg2 = db.register_files([f2], auto_dedup=True)
    assert reg2 == 0
    assert db.get_stats()["total"] == 1

    # 3. BatchOrchestrator 실행 시 auto_dedup=True 및 auto_merge_continuity=True 정상 동작 확인
    engine = GeminiVisionEngine(mock_mode=True)
    orch = BatchOrchestrator(db=db, engine=engine, max_workers=2)
    res = await orch.run_batch(limit=5, auto_dedup=True, auto_merge_continuity=True)
    assert res["total"] == 1
    assert res["success"] == 1
    assert "merged_stories" in res


def test_scanned_file_info_hints_compatibility():
    from gp_newspaper_ocr.orchestrator.scanner import ScannedFileInfo
    from gp_newspaper_ocr.orchestrator.db import PathHints

    # 1. PathHints 인스턴스로 전달
    hints_obj = PathHints(issue_date="1979-05-28", page_num=1, issue_number=1, issue_folder="1979.05.28(1호)")
    item1 = ScannedFileInfo(
        file_path="C:/test/1.jpg",
        file_name="1.jpg",
        parent_folder="test",
        task_id="test_1",
        extension=".jpg",
        file_size_bytes=1000,
        file_size_mb=0.01,
        file_hash="abc",
        hints=hints_obj,
    )
    assert item1.hints.page_num == 1

    # 2. dict로 전달
    item2 = ScannedFileInfo(
        file_path="C:/test/2.jpg",
        file_name="2.jpg",
        parent_folder="test",
        task_id="test_2",
        extension=".jpg",
        file_size_bytes=1000,
        file_size_mb=0.01,
        file_hash="abc",
        hints={"issue_date": "1979-05-28", "page_num": 2},
    )
    assert item2.hints["page_num"] == 2


def test_scanner_and_db_multipage_pdf_duplicate_detection(tmp_path: Path):
    from reportlab.pdfgen import canvas

    input_dir = tmp_path / "input"
    folder_a = input_dir / "1990.05.01(100호)"
    folder_b = input_dir / "copy_1990"
    folder_a.mkdir(parents=True)
    folder_b.mkdir(parents=True)

    pdf_a = folder_a / "전체.pdf"
    pdf_b = folder_b / "복사본.pdf"

    c = canvas.Canvas(str(pdf_a))
    c.drawString(72, 720, "Page 1")
    c.showPage()
    c.drawString(72, 720, "Page 2")
    c.showPage()
    c.save()
    pdf_b.write_bytes(pdf_a.read_bytes())

    db = CheckpointDatabase(tmp_path / "pdf_dup.sqlite")
    reg_a = db.register_files([pdf_a])
    assert reg_a == 2  # 2페이지 다중 분할 등록

    # 동일 내용의 다중 페이지 PDF 복사본 재등록 시 중복 차단
    reg_b = db.register_files([pdf_b])
    assert reg_b == 0

    # scanner에서도 _p01 접미사가 제거된 베이스 해시로 duplicate 판정
    summary = scan_and_analyze_directory(input_dir, db=db)
    assert any(d.file_name == "복사본.pdf" for d in summary.duplicate_files)
    assert summary.new_files_count == 0


def test_scanner_and_db_ignore_appledouble_and_macosx_junk(tmp_path: Path):
    in_dir = tmp_path / "archive"
    issue_dir = in_dir / "1995.03.01(401호)"
    macosx_dir = in_dir / "__MACOSX" / "1995.03.01(401호)"
    hidden_dir = in_dir / ".git"
    issue_dir.mkdir(parents=True)
    macosx_dir.mkdir(parents=True)
    hidden_dir.mkdir(parents=True)

    valid_img = issue_dir / "1면.tif"
    appledouble = issue_dir / "._1면.tif"
    macosx_img = macosx_dir / "1면.tif"
    hidden_img = hidden_dir / "test.jpg"

    Image.new("RGB", (40, 40), (255, 255, 255)).save(valid_img, format="TIFF")
    appledouble.write_bytes(b"\x00\x05\x16\x07AppleDouble")
    macosx_img.write_bytes(valid_img.read_bytes())
    hidden_img.write_bytes(b"not-an-image")

    db = CheckpointDatabase(tmp_path / "ignore_test.sqlite")
    summary = scan_and_analyze_directory(in_dir, db=db)
    assert summary.total_files_count == 1
    assert summary.new_files_count == 1
    assert [f.file_name for f in summary.new_files] == ["1면.tif"]

    # DB 직접 등록 시에도 ._*, __MACOSX, 점 폴더는 자동 제외되어야 함
    registered = db.register_files([valid_img, appledouble, macosx_img, hidden_img])
    assert registered == 1
    assert db.get_stats()["total"] == 1


def test_scanner_skips_tongbon_when_individual_pages_exist(tmp_path: Path):
    issue_dir = tmp_path / "500호"
    issue_dir.mkdir(parents=True)
    (issue_dir / "500호_01면.jpg").write_bytes(b"page1-content")
    (issue_dir / "500호_02면.jpg").write_bytes(b"page2-content")
    (issue_dir / "500호_통합본.jpg").write_bytes(b"merged-content")

    db = CheckpointDatabase(tmp_path / "tongbon_test.sqlite")
    summary = scan_and_analyze_directory(issue_dir, db=db)
    assert [f.file_name for f in summary.new_files] == ["500호_01면.jpg", "500호_02면.jpg"]
    assert [f.file_name for f in summary.duplicate_files] == ["500호_통합본.jpg"]


