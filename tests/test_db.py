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

