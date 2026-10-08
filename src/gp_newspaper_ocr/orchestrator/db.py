from __future__ import annotations

import sqlite3
import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
from pydantic import BaseModel


class TaskRecord(BaseModel):
    task_id: str
    file_path: str
    issue_date: Optional[str] = None
    page_num: Optional[int] = None
    status: str  # 'pending', 'processing', 'completed', 'failed', 'needs_review'
    retry_count: int = 0
    error_message: Optional[str] = None
    created_at: str
    updated_at: str
    output_dir: Optional[str] = None


class CheckpointDatabase:
    """4,000장 신문 지면 배치 처리 상태를 영속화하고 중단 시점 복원을 보장하는 SQLite DB 관리자."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS page_tasks (
                    task_id TEXT PRIMARY KEY,
                    file_path TEXT NOT NULL,
                    issue_date TEXT,
                    page_num INTEGER,
                    status TEXT NOT NULL DEFAULT 'pending',
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    output_dir TEXT
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_status ON page_tasks(status)")
            conn.commit()

    def register_files(self, file_paths: List[Path]) -> int:
        """새로운 이미지 파일 목록을 pending 상태로 등록합니다 (이미 등록된 파일은 무시)."""
        import re
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        inserted_count = 0

        with self._get_connection() as conn:
            for p in file_paths:
                # 상위 폴더명이 특정 호수/날짜인 경우 task_id에 포함하여 고유성 보장
                parent_name = p.parent.name
                if parent_name and parent_name not in {"input", ".", "data", ""}:
                    task_id = f"{parent_name}_{p.stem}"
                else:
                    task_id = p.stem

                # 파일 경로로부터 발행일 및 면수 힌트 추출 (예: 1994.10.18(201호)/1면.jpg)
                hint_date = None
                hint_page = None
                date_match = re.search(r'(\d{4})[.-](\d{1,2})[.-](\d{1,2})', str(p))
                if date_match:
                    y, m, d = date_match.groups()
                    hint_date = f"{y}-{int(m):02d}-{int(d):02d}"

                page_match = re.search(r'(\d+)\s*면', p.name) or re.search(r'[pP](\d+)', p.name)
                if page_match:
                    hint_page = int(page_match.group(1))

                cursor = conn.execute(
                    """
                    INSERT OR IGNORE INTO page_tasks 
                    (task_id, file_path, issue_date, page_num, status, retry_count, created_at, updated_at)
                    VALUES (?, ?, ?, ?, 'pending', 0, ?, ?)
                    """,
                    (task_id, str(p.resolve()), hint_date, hint_page, now, now),
                )
                if cursor.rowcount > 0:
                    inserted_count += 1
            conn.commit()
        return inserted_count

    def get_stats(self) -> Dict[str, int]:
        """현재 전체 및 상태별 작업 건수를 반환합니다."""
        stats = {
            "total": 0,
            "pending": 0,
            "processing": 0,
            "completed": 0,
            "failed": 0,
            "needs_review": 0,
        }
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) as count FROM page_tasks GROUP BY status"
            ).fetchall()
            for r in rows:
                status = r["status"]
                cnt = r["count"]
                if status in stats:
                    stats[status] = cnt
            total_row = conn.execute("SELECT COUNT(*) as count FROM page_tasks").fetchone()
            if total_row:
                stats["total"] = total_row["count"]
        return stats

    def get_pending_tasks(self, limit: Optional[int] = None) -> List[TaskRecord]:
        """처리 대기 중인 작업을 반환합니다."""
        query = "SELECT * FROM page_tasks WHERE status = 'pending' ORDER BY created_at ASC"
        if limit:
            query += f" LIMIT {limit}"

        with self._get_connection() as conn:
            rows = conn.execute(query).fetchall()
            return [TaskRecord(**dict(r)) for r in rows]

    def set_task_status(
        self,
        task_id: str,
        status: str,
        error_message: Optional[str] = None,
        issue_date: Optional[str] = None,
        page_num: Optional[int] = None,
        output_dir: Optional[str] = None,
        increment_retry: bool = False,
    ) -> None:
        """작업 상태 및 메타데이터를 갱신합니다."""
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self._get_connection() as conn:
            if increment_retry:
                conn.execute(
                    """
                    UPDATE page_tasks
                    SET status = ?, error_message = ?, updated_at = ?, retry_count = retry_count + 1
                    WHERE task_id = ?
                    """,
                    (status, error_message, now, task_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE page_tasks
                    SET status = ?, 
                        error_message = coalesce(?, error_message),
                        issue_date = coalesce(?, issue_date),
                        page_num = coalesce(?, page_num),
                        output_dir = coalesce(?, output_dir),
                        updated_at = ?
                    WHERE task_id = ?
                    """,
                    (status, error_message, issue_date, page_num, output_dir, now, task_id),
                )
            conn.commit()

    def reset_failed_tasks(self) -> int:
        """실패한 작업들을 다시 pending 상태로 재설정합니다."""
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                UPDATE page_tasks
                SET status = 'pending', error_message = NULL, updated_at = ?
                WHERE status = 'failed'
                """,
                (now,),
            )
            conn.commit()
            return cursor.rowcount

    def get_all_tasks(self, limit: int = 100, offset: int = 0) -> List[TaskRecord]:
        """작업 목록을 페이지 단위로 조회합니다."""
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM page_tasks ORDER BY updated_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
            return [TaskRecord(**dict(r)) for r in rows]
