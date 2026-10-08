from __future__ import annotations

import re
import sqlite3
import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
from pydantic import BaseModel


# 상위 폴더명이 아래 값이면 task_id에 포함하지 않음 (의미 없는 일반 폴더)
_GENERIC_PARENT_NAMES = {"input", ".", "data", "", "uploaded_temp"}


def make_task_id(file_path: Path) -> str:
    """
    파일 경로로부터 고유 작업 ID를 생성합니다.
    **모든 등록/상태 갱신 경로는 반드시 이 함수를 사용해야 합니다.**
    예: sample/1994.10.18(201호)/1면.jpg -> '1994.10.18(201호)_1면'
    """
    p = Path(file_path)
    parent_name = p.parent.name
    if parent_name and parent_name not in _GENERIC_PARENT_NAMES:
        return f"{parent_name}_{p.stem}"
    return p.stem


class PathHints(BaseModel):
    """파일/폴더 이름에서 추출한 신뢰 가능한 메타데이터 힌트"""
    issue_date: Optional[str] = None
    page_num: Optional[int] = None
    issue_number: Optional[int] = None
    issue_folder: Optional[str] = None


def parse_path_hints(file_path: Path) -> PathHints:
    """
    경로에서 발행일/면수/호수를 추출합니다.
    예: '1994.10.18(201호)/3면.jpg' -> 1994-10-18, 3면, 201호
        'pdf_extracted/1994.10.18(201호)/전체_p03.jpg' -> 1994-10-18, 3면, 201호
    """
    p = Path(file_path)
    hints = PathHints(issue_folder=p.parent.name or None)

    # 발행일: 파일명 -> 상위 폴더 순으로 탐색 (가장 가까운 값 우선)
    for part in [p.stem] + [anc.name for anc in p.parents][:3]:
        m = re.search(r"(1[89]\d{2}|20\d{2})[.\-_](\d{1,2})[.\-_](\d{1,2})", part)
        if m:
            y, mo, d = m.groups()
            if 1 <= int(mo) <= 12 and 1 <= int(d) <= 31:
                hints.issue_date = f"{y}-{int(mo):02d}-{int(d):02d}"
                break

    # 면수: '3면' 우선, 없으면 '_p03' / 'p3' 형식
    m = re.search(r"(\d+)\s*면", p.stem) or re.search(r"(?:^|[_\-\s])[pP](\d{1,3})$", p.stem)
    if m:
        hints.page_num = int(m.group(1))

    # 호수: '(201호)' 또는 '제201호'
    for part in [p.stem] + [anc.name for anc in p.parents][:3]:
        m = re.search(r"(\d+)\s*호", part)
        if m:
            hints.issue_number = int(m.group(1))
            break

    return hints


class TaskRecord(BaseModel):
    task_id: str
    file_path: str
    issue_date: Optional[str] = None
    page_num: Optional[int] = None
    status: str  # 'pending', 'processing', 'completed', 'failed', 'needs_review'
    retry_count: int = 0
    error_message: Optional[str] = None
    review_notes: Optional[str] = None
    created_at: str
    updated_at: str
    output_dir: Optional[str] = None


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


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

            # 마이그레이션: review_notes 컬럼 추가 (기존 DB 호환)
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(page_tasks)").fetchall()}
            if "review_notes" not in cols:
                conn.execute("ALTER TABLE page_tasks ADD COLUMN review_notes TEXT")

            # API 사용량(토큰) 기록 테이블
            conn.execute("""
                CREATE TABLE IF NOT EXISTS api_usage (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT,
                    call_type TEXT NOT NULL,
                    model TEXT,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
            """)
            conn.commit()

    # ------------------------------------------------------------------
    # 작업 등록 / 조회
    # ------------------------------------------------------------------
    def register_files(self, file_paths: List[Path]) -> int:
        """새로운 이미지 파일 목록을 pending 상태로 등록합니다 (이미 등록된 task_id는 무시)."""
        now = _now()
        inserted_count = 0
        with self._get_connection() as conn:
            for p in file_paths:
                p = Path(p)
                hints = parse_path_hints(p)
                cursor = conn.execute(
                    """
                    INSERT OR IGNORE INTO page_tasks
                    (task_id, file_path, issue_date, page_num, status, retry_count, created_at, updated_at)
                    VALUES (?, ?, ?, ?, 'pending', 0, ?, ?)
                    """,
                    (make_task_id(p), str(p.resolve()), hints.issue_date, hints.page_num, now, now),
                )
                if cursor.rowcount > 0:
                    inserted_count += 1
            conn.commit()
        return inserted_count

    def ensure_task(self, file_path: Path) -> str:
        """파일을 (없으면) 등록하고 task_id를 반환합니다."""
        self.register_files([Path(file_path)])
        return make_task_id(Path(file_path))

    def get_task(self, task_id: str) -> Optional[TaskRecord]:
        with self._get_connection() as conn:
            row = conn.execute("SELECT * FROM page_tasks WHERE task_id = ?", (task_id,)).fetchone()
            return TaskRecord(**dict(row)) if row else None

    def find_task_by_output_dir(self, output_dir: Path) -> Optional[TaskRecord]:
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM page_tasks WHERE output_dir = ? LIMIT 1", (str(output_dir),)
            ).fetchone()
            return TaskRecord(**dict(row)) if row else None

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
                if r["status"] in stats:
                    stats[r["status"]] = r["count"]
            total_row = conn.execute("SELECT COUNT(*) as count FROM page_tasks").fetchone()
            if total_row:
                stats["total"] = total_row["count"]
        return stats

    def get_pending_tasks(self, limit: Optional[int] = None) -> List[TaskRecord]:
        """처리 대기 중인 작업을 반환합니다."""
        query = "SELECT * FROM page_tasks WHERE status = 'pending' ORDER BY created_at ASC"
        params: tuple = ()
        if limit:
            query += " LIMIT ?"
            params = (int(limit),)
        with self._get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [TaskRecord(**dict(r)) for r in rows]

    def get_tasks_by_status(self, statuses: List[str], limit: int = 5000) -> List[TaskRecord]:
        placeholders = ",".join("?" for _ in statuses)
        with self._get_connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM page_tasks WHERE status IN ({placeholders}) ORDER BY updated_at DESC LIMIT ?",
                (*statuses, limit),
            ).fetchall()
            return [TaskRecord(**dict(r)) for r in rows]

    def get_all_tasks(self, limit: int = 100, offset: int = 0) -> List[TaskRecord]:
        """작업 목록을 페이지 단위로 조회합니다."""
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM page_tasks ORDER BY updated_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
            return [TaskRecord(**dict(r)) for r in rows]

    # ------------------------------------------------------------------
    # 상태 갱신
    # ------------------------------------------------------------------
    def set_task_status(
        self,
        task_id: str,
        status: str,
        error_message: Optional[str] = None,
        issue_date: Optional[str] = None,
        page_num: Optional[int] = None,
        output_dir: Optional[str] = None,
        increment_retry: bool = False,
        review_notes: Optional[str] = None,
        clear_error: bool = False,
    ) -> bool:
        """
        작업 상태 및 메타데이터를 갱신합니다.
        반환값: 실제로 갱신된 행이 있으면 True (task_id 불일치 시 False — 조용히 실패하지 않도록 확인 가능).
        """
        now = _now()
        with self._get_connection() as conn:
            if increment_retry:
                cursor = conn.execute(
                    """
                    UPDATE page_tasks
                    SET status = ?, error_message = ?, updated_at = ?, retry_count = retry_count + 1
                    WHERE task_id = ?
                    """,
                    (status, error_message, now, task_id),
                )
            else:
                cursor = conn.execute(
                    """
                    UPDATE page_tasks
                    SET status = ?,
                        error_message = CASE WHEN ? THEN NULL ELSE coalesce(?, error_message) END,
                        review_notes = CASE WHEN ? THEN ? ELSE review_notes END,
                        issue_date = coalesce(?, issue_date),
                        page_num = coalesce(?, page_num),
                        output_dir = coalesce(?, output_dir),
                        updated_at = ?
                    WHERE task_id = ?
                    """,
                    (
                        status,
                        1 if clear_error else 0, error_message,
                        1 if review_notes is not None else 0, review_notes,
                        issue_date, page_num, output_dir, now, task_id,
                    ),
                )
            conn.commit()
            return cursor.rowcount > 0

    def reset_failed_tasks(self) -> int:
        """실패한 작업들을 다시 pending 상태로 재설정합니다."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                UPDATE page_tasks
                SET status = 'pending', error_message = NULL, updated_at = ?
                WHERE status = 'failed'
                """,
                (_now(),),
            )
            conn.commit()
            return cursor.rowcount

    def reset_stuck_processing(self) -> int:
        """비정상 종료로 'processing'에 멈춘 작업을 pending으로 되돌립니다."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "UPDATE page_tasks SET status = 'pending', updated_at = ? WHERE status = 'processing'",
                (_now(),),
            )
            conn.commit()
            return cursor.rowcount

    # ------------------------------------------------------------------
    # API 사용량
    # ------------------------------------------------------------------
    def record_usage(
        self,
        task_id: Optional[str],
        call_type: str,
        model: Optional[str],
        prompt_tokens: int,
        output_tokens: int,
        total_tokens: int,
    ) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO api_usage (task_id, call_type, model, prompt_tokens, output_tokens, total_tokens, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (task_id, call_type, model, int(prompt_tokens), int(output_tokens), int(total_tokens), _now()),
            )
            conn.commit()

    def get_usage_summary(self) -> Dict[str, Any]:
        """호출 유형별 누적 토큰 사용량 및 지면당 평균을 반환합니다."""
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT call_type, COUNT(*) AS calls,
                       SUM(prompt_tokens) AS prompt_tokens,
                       SUM(output_tokens) AS output_tokens,
                       SUM(total_tokens) AS total_tokens,
                       COUNT(DISTINCT task_id) AS pages
                FROM api_usage GROUP BY call_type
                """
            ).fetchall()
            by_type = {r["call_type"]: dict(r) for r in rows}
            pages_row = conn.execute(
                "SELECT COUNT(DISTINCT task_id) AS pages FROM api_usage WHERE task_id IS NOT NULL"
            ).fetchone()

        prompt = sum((v["prompt_tokens"] or 0) for v in by_type.values())
        output = sum((v["output_tokens"] or 0) for v in by_type.values())
        total = sum((v["total_tokens"] or 0) for v in by_type.values())
        pages = pages_row["pages"] if pages_row else 0
        return {
            "by_type": by_type,
            "prompt_tokens": prompt,
            "output_tokens": output,
            "total_tokens": total,
            "pages": pages,
            "avg_total_tokens_per_page": (total / pages) if pages else 0,
        }
