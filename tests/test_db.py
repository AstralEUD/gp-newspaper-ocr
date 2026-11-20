import pytest
from pathlib import Path
from gp_newspaper_ocr.orchestrator.db import CheckpointDatabase


def test_checkpoint_database_operations(tmp_path: Path):
    db_file = tmp_path / "test_run_state.sqlite"
    db = CheckpointDatabase(db_file)

    # 1. 초기 통계
    stats = db.get_stats()
    assert stats["total"] == 0
    assert stats["pending"] == 0

    # 2. 파일 등록
    dummy_files = [
        tmp_path / "page_001.jpg",
        tmp_path / "page_002.jpg",
        tmp_path / "page_003.jpg",
    ]
    for f in dummy_files:
        f.touch()

    count = db.register_files(dummy_files)
    assert count == 3

    # 중복 등록 시 무시되는지 검증
    count_again = db.register_files(dummy_files)
    assert count_again == 0

    stats = db.get_stats()
    assert stats["total"] == 3
    assert stats["pending"] == 3

    # 3. 작업 진행 및 완료 처리
    pending = db.get_pending_tasks(limit=1)
    assert len(pending) == 1
    t1 = pending[0]

    db.set_task_status(
        task_id=t1.task_id,
        status="completed",
        issue_date="1985-05-15",
        page_num=1,
        output_dir=str(tmp_path / "output_1"),
    )

    stats = db.get_stats()
    assert stats["completed"] == 1
    assert stats["pending"] == 2

    # 4. 실패 및 재시도
    t2 = db.get_pending_tasks(limit=1)[0]
    db.set_task_status(
        task_id=t2.task_id,
        status="failed",
        error_message="RateLimitExceeded",
        increment_retry=True,
    )

    stats = db.get_stats()
    assert stats["failed"] == 1
    assert stats["pending"] == 1

    # 실패 건 재설정
    reset_cnt = db.reset_failed_tasks()
    assert reset_cnt == 1

    stats = db.get_stats()
    assert stats["failed"] == 0
    assert stats["pending"] == 2

    # 5. 비정상 중단 복구 (stuck processing reset)
    db.set_task_status(task_id=t1.task_id, status="processing")
    stuck_reset = db.reset_stuck_processing()
    assert stuck_reset == 1
    t1_reloaded = db.get_pending_tasks(limit=10)
    assert any(t.task_id == t1.task_id for t in t1_reloaded)

    # 6. 토큰 사용량 기록 및 요약 검증
    db.record_usage(
        task_id=t1.task_id,
        call_type="vlm_layout",
        model="gemini-3.8-flash",
        prompt_tokens=1500,
        output_tokens=800,
        total_tokens=2300,
    )
    db.record_usage(
        task_id=t1.task_id,
        call_type="ai_verification",
        model="gemini-3.8-flash",
        prompt_tokens=500,
        output_tokens=200,
        total_tokens=700,
    )

    usage_sum = db.get_usage_summary()
    assert usage_sum["total_tokens"] == 3000
    assert usage_sum["prompt_tokens"] == 2000
    assert usage_sum["output_tokens"] == 1000
    assert usage_sum["pages"] == 1
    assert "vlm_layout" in usage_sum["by_type"]
    assert "ai_verification" in usage_sum["by_type"]
    assert "gemini-3.8-flash" in usage_sum["by_model"]


def test_db_nested_task_id_pagination_and_cost_estimate(tmp_path: Path):
    from gp_newspaper_ocr.orchestrator.db import make_task_id

    # 중첩 연도/월 폴더에서 task_id 충돌 방지 검증
    f_1988 = tmp_path / "1988" / "01" / "1면.jpg"
    f_1989 = tmp_path / "1989" / "01" / "1면.jpg"
    f_1988.parent.mkdir(parents=True)
    f_1989.parent.mkdir(parents=True)
    f_1988.write_bytes(b"img_1988")
    f_1989.write_bytes(b"img_1989")

    tid_88 = make_task_id(f_1988)
    tid_89 = make_task_id(f_1989)
    assert tid_88 == "1988_01_1면"
    assert tid_89 == "1989_01_1면"
    assert tid_88 != tid_89

    db = CheckpointDatabase(tmp_path / "pag.sqlite")
    db.register_files([f_1988, f_1989])
    db.set_task_status(tid_88, status="completed", output_dir=str(tmp_path / "out88"))

    rows_p, total_cnt = db.query_tasks(statuses=["completed", "pending"], search="1988", limit=10, offset=0)
    assert total_cnt == 1
    assert rows_p[0].task_id == tid_88

    # 무료(K-EXAONE) vs 유료(Gemini) 구분 비용 산정 검증
    db.record_usage(tid_88, "vlm_layout", "gemini-4-hydrogen", 1_000_000, 500_000, 1_500_000)
    db.record_usage(tid_88, "ai_verification", "k-exaone_v2.5", 2_000_000, 1_000_000, 3_000_000)
    cost = db.estimate_usage_cost(price_input_per_1m=2.0, price_output_per_1m=8.0)
    assert cost["paid_prompt_tokens"] == 1_000_000
    assert cost["paid_output_tokens"] == 500_000
    assert cost["free_tokens"] == 3_000_000
    assert cost["total_cost_usd"] == 6.0  # 1M*2.0 + 0.5M*8.0


def test_parse_path_hints_issue_number_spread_and_safe_dedup(tmp_path: Path):
    from gp_newspaper_ocr.orchestrator.db import parse_path_hints

    # 1. '460/1.PDF' -> issue_number는 파일명(1)이 아니라 폴더명(460)이어야 함
    h1 = parse_path_hints(tmp_path / "460" / "1.PDF")
    assert h1.page_num == 1
    assert h1.issue_number == 460
    assert h1.is_spread is False

    # 2. 펼침면 및 개정본 판별
    h_spread = parse_path_hints(tmp_path / "471" / "4-5.PDF")
    assert h_spread.page_num == 4
    assert h_spread.issue_number == 471
    assert h_spread.is_spread is True
    assert h_spread.spread_end_page == 5

    h_spread_kr = parse_path_hints(tmp_path / "435호 PDF" / "10~11면 흑백.PDF")
    assert h_spread_kr.page_num == 10
    assert h_spread_kr.issue_number == 435
    assert h_spread_kr.is_spread is True
    assert h_spread_kr.spread_end_page == 11

    h_var = parse_path_hints(tmp_path / "429호 PDF" / "3-1.PDF")
    assert h_var.page_num == 3
    assert h_var.issue_number == 429
    assert h_var.is_spread is False
    assert h_var.variant_tag == "3-1"

    h_comb = parse_path_hints(tmp_path / "448" / "448호 통합본_1.jpg")
    assert h_comb.page_num == 1
    assert h_comb.issue_number == 448

    # 3. set_task_status completed 전환 시 이전 error_message / review_notes 정리
    db = CheckpointDatabase(tmp_path / "clean_err.sqlite")
    f_ok = tmp_path / "1988.05.15_1면.jpg"
    f_ok.write_bytes(b"ok")
    tid = db.ensure_task(f_ok)
    db.set_task_status(tid, status="failed", error_message="옛 오류", review_notes="옛 메모")
    db.set_task_status(tid, status="completed", output_dir=str(tmp_path / "out_ok"))
    rec = db.get_task(tid)
    assert rec is not None
    assert rec.error_message is None
    assert rec.review_notes is None

    # 4. deduplicate_tasks: 서로 다른 폴더의 동일 날짜/면수 또는 3.PDF vs 3-1.PDF 개정본 보호
    dir_a = tmp_path / "1990.05.01(100호)"
    dir_b = tmp_path / "1990.05.01_성심(100호)"
    dir_a.mkdir()
    dir_b.mkdir()
    fa = dir_a / "3.jpg"
    fb = dir_b / "3.jpg"
    fc = dir_a / "3-1.jpg"
    fa.write_bytes(b"campus-a-page-3")
    fb.write_bytes(b"campus-b-page-3")
    fc.write_bytes(b"campus-a-page-3-rev1")
    db.register_files([fa, fb, fc], auto_dedup=False)
    for f_cur in (fa, fb, fc):
        t_cur = db.get_task(f"{f_cur.parent.name}_{f_cur.stem}")
        assert t_cur is not None
        db.set_task_status(t_cur.task_id, status="pending", issue_date="1990-05-01", page_num=3)

    dedup_res = db.deduplicate_tasks()
    assert dedup_res["deleted_count"] == 0
    assert db.get_stats()["pending"] >= 3


