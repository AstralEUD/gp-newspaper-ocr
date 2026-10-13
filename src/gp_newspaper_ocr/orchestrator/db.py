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

    # 면수: '3면' 우선, 없으면 '_p03' / 'p3' 형식, 또는 파일명이 순수 숫자/범위인 경우(예: '1.PDF', '2.PDF', '3-1.PDF', '6,7.PDF')
    m = (
        re.search(r"(\d+)\s*면", p.stem)
        or re.search(r"(?:^|[_\-\s])[pP](\d{1,3})$", p.stem)
        or re.match(r"^(\d{1,3})(?:[,\-_~].*)?$", p.stem)
    )
    if m:
        hints.page_num = int(m.group(1))

    # 호수: '(201호)', '제201호', 또는 폴더명이 순수 숫자인 경우 (예: '445')
    for part in [p.stem] + [anc.name for anc in p.parents][:3]:
        m = re.search(r"(\d+)\s*호", part)
        if m:
            hints.issue_number = int(m.group(1))
            break
        # 폴더명이 순수 3~4자리 숫자인 경우 호수로 인식
        m_pure = re.match(r"^(\d{1,4})$", part.strip())
        if m_pure:
            hints.issue_number = int(m_pure.group(1))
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
    file_hash: Optional[str] = None
    created_at: str
    updated_at: str
    output_dir: Optional[str] = None


import zoneinfo

KST = zoneinfo.ZoneInfo("Asia/Seoul")


def _now() -> str:
    """한국 표준시(KST, UTC+9) 기준 현재 시각 ISO8601 문자열을 반환합니다."""
    return datetime.datetime.now(KST).isoformat()


class CheckpointDatabase:
    """4,000장 신문 지면 배치 처리 상태를 영속화하고 중단 시점 복원을 보장하는 SQLite DB 관리자."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=60.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 60000")
        return conn

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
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

            # 마이그레이션: review_notes 및 file_hash 컬럼 추가 (기존 DB 호환)
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(page_tasks)").fetchall()}
            if "review_notes" not in cols:
                conn.execute("ALTER TABLE page_tasks ADD COLUMN review_notes TEXT")
            if "file_hash" not in cols:
                conn.execute("ALTER TABLE page_tasks ADD COLUMN file_hash TEXT")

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
    def register_files(self, file_paths: List[Path], auto_dedup: bool = True) -> int:
        """새로운 이미지 파일 목록을 pending 상태로 등록합니다.
        
        - 이미 등록된 task_id, 동일 file_path, 동일 file_hash를 자동 감지하여 중복 등록 방지.
        - auto_dedup=True 시 등록 후 중복 대기 큐 자동 정리를 수행합니다.
        """
        from gp_newspaper_ocr.orchestrator.scanner import compute_fast_file_hash

        now = _now()
        inserted_count = 0
        with self._get_connection() as conn:
            existing_rows = conn.execute("SELECT file_path, file_hash, task_id FROM page_tasks").fetchall()
            existing_paths = {str(Path(r["file_path"]).resolve()).lower() for r in existing_rows if r["file_path"]}
            existing_hashes = {r["file_hash"] for r in existing_rows if r["file_hash"]}
            existing_tids = {r["task_id"] for r in existing_rows if r["task_id"]}

            for p in file_paths:
                p = Path(p)
                if not p.exists() or not p.is_file():
                    continue

                norm_p = str(p.resolve()).lower()
                tid = make_task_id(p)
                hints = parse_path_hints(p)

                # 다중 페이지 PDF 감지 (2페이지 이상이고 파일명 자체에 특정 면수가 지정되지 않은 문서)
                is_multi_page = False
                pdf_page_count = 1
                if p.suffix.lower() == ".pdf" and hints.page_num is None:
                    try:
                        import pypdfium2 as pdfium
                        doc = pdfium.PdfDocument(str(p))
                        try:
                            pdf_page_count = len(doc)
                            if pdf_page_count > 1:
                                is_multi_page = True
                        finally:
                            doc.close()
                    except Exception:
                        pass

                if is_multi_page:
                    f_hash = compute_fast_file_hash(p)
                    for page_i in range(1, pdf_page_count + 1):
                        sub_tid = f"{tid}_p{page_i:02d}"
                        if sub_tid in existing_tids:
                            continue
                        cursor = conn.execute(
                            """
                            INSERT OR IGNORE INTO page_tasks
                            (task_id, file_path, file_hash, issue_date, page_num, status, retry_count, created_at, updated_at)
                            VALUES (?, ?, ?, ?, ?, 'pending', 0, ?, ?)
                            """,
                            (sub_tid, str(p.resolve()), f"{f_hash}_p{page_i:02d}" if f_hash else None, hints.issue_date, page_i, now, now),
                        )
                        if cursor.rowcount > 0:
                            inserted_count += 1
                            existing_tids.add(sub_tid)
                    continue

                if norm_p in existing_paths or tid in existing_tids:
                    continue

                f_hash = compute_fast_file_hash(p)
                if f_hash and f_hash in existing_hashes:
                    # 동일한 내용(해시)의 파일이 이미 존재하므로 중복 등록 방지
                    continue

                cursor = conn.execute(
                    """
                    INSERT OR IGNORE INTO page_tasks
                    (task_id, file_path, file_hash, issue_date, page_num, status, retry_count, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, 'pending', 0, ?, ?)
                    """,
                    (tid, str(p.resolve()), f_hash, hints.issue_date, hints.page_num, now, now),
                )
                if cursor.rowcount > 0:
                    inserted_count += 1
                    existing_paths.add(norm_p)
                    existing_tids.add(tid)
                    if f_hash:
                        existing_hashes.add(f_hash)

            conn.commit()

        if auto_dedup and inserted_count > 0:
            self.deduplicate_tasks()

        return inserted_count

    def expand_multipage_pdf_tasks(self) -> Dict[str, int]:
        """
        기존 DB에 면수(page_num) 없이 통째로 등록된 다중 페이지 PDF 작업들을
        각 지면별 태스크(_p01, _p02, ...)로 자동 분할 및 갱신합니다.
        단일 페이지 PDF 작업의 경우 파일명 힌트 또는 1면으로 면수를 보정합니다.
        """
        import pypdfium2 as pdfium
        from gp_newspaper_ocr.orchestrator.scanner import compute_fast_file_hash

        now = _now()
        expanded_tasks = 0
        updated_singles = 0

        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT task_id, file_path, status, issue_date, file_hash FROM page_tasks WHERE page_num IS NULL"
            ).fetchall()

            for r in rows:
                tid = r["task_id"]
                fp_str = r["file_path"]
                status = r["status"]
                iss_date = r["issue_date"]
                f_hash = r["file_hash"]

                if not fp_str or not fp_str.lower().endswith(".pdf"):
                    continue

                p = Path(fp_str)
                if not p.exists():
                    continue

                hints = parse_path_hints(p)

                try:
                    doc = pdfium.PdfDocument(str(p))
                    n_pages = len(doc)
                    doc.close()
                except Exception:
                    continue

                if n_pages > 1:
                    if not f_hash:
                        f_hash = compute_fast_file_hash(p)

                    # 기존 미분할 단일 태스크 삭제
                    conn.execute("DELETE FROM page_tasks WHERE task_id = ?", (tid,))

                    for page_i in range(1, n_pages + 1):
                        sub_tid = f"{tid}_p{page_i:02d}"
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO page_tasks
                            (task_id, file_path, file_hash, issue_date, page_num, status, retry_count, created_at, updated_at)
                            VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
                            """,
                            (sub_tid, str(p.resolve()), f"{f_hash}_p{page_i:02d}" if f_hash else None, iss_date or hints.issue_date, page_i, status, now, now),
                        )
                        expanded_tasks += 1
                elif n_pages == 1:
                    target_page = hints.page_num or 1
                    conn.execute(
                        "UPDATE page_tasks SET page_num = ?, updated_at = ? WHERE task_id = ?",
                        (target_page, now, tid),
                    )
                    updated_singles += 1

            conn.commit()

        return {"expanded_tasks": expanded_tasks, "updated_singles": updated_singles}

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

    def get_task_by_id(self, task_id: str) -> Optional[TaskRecord]:
        """특정 task_id에 해당하는 작업 기록을 조회합니다."""
        with self._get_connection() as conn:
            row = conn.execute("SELECT * FROM page_tasks WHERE task_id = ?", (task_id,)).fetchone()
            return TaskRecord(**dict(row)) if row else None

    def remove_tasks(self, task_ids: List[str]) -> int:
        """지정된 task_id 목록을 데이터베이스에서 삭제합니다."""
        if not task_ids:
            return 0
        placeholders = ",".join("?" for _ in task_ids)
        with self._get_connection() as conn:
            cursor = conn.execute(
                f"DELETE FROM page_tasks WHERE task_id IN ({placeholders})",
                tuple(task_ids),
            )
            conn.commit()
            return cursor.rowcount

    def purge_all_tasks(self, status: Optional[str] = None) -> int:
        """데이터베이스의 작업들을 초기화/삭제합니다. status가 None이면 전체 초기화."""
        with self._get_connection() as conn:
            if status:
                cursor = conn.execute("DELETE FROM page_tasks WHERE status = ?", (status,))
            else:
                cursor = conn.execute("DELETE FROM page_tasks")
            conn.commit()
            return cursor.rowcount

    def update_tasks_status(self, task_ids: List[str], target_status: str) -> int:
        """선택된 작업들의 상태를 일괄 변경합니다 (예: pending, completed, needs_review 등)."""
        if not task_ids:
            return 0
        placeholders = ",".join("?" for _ in task_ids)
        now = _now()
        with self._get_connection() as conn:
            cursor = conn.execute(
                f"UPDATE page_tasks SET status = ?, updated_at = ? WHERE task_id IN ({placeholders})",
                (target_status, now, *task_ids),
            )
            conn.commit()
            return cursor.rowcount

    def deduplicate_tasks(self) -> Dict[str, int]:
        """
        작업 큐(page_tasks) 내의 중복 작업을 자동으로 탐지하고 정리합니다.
        1) 동일한 file_path를 가진 중복 pending 작업 제거
        2) 동일한 file_hash를 가진 파일이 이미 completed/needs_review인 경우 pending 삭제
        3) 동일한 file_hash를 가진 복수의 pending 작업 중 최초 1건만 보존
        4) 동일한 (issue_date, page_num)에 대해 이미 완료/검수대기된 지면이 있을 경우 중복 pending 제거
        5) 동일한 (issue_date, page_num)을 가진 복수의 pending 작업 중 최초 1건만 남기고 제거
        """
        deleted_count = 0
        with self._get_connection() as conn:
            # 1. 동일 file_path 중복 (가장 먼저 등록된 작업 1건만 남기고 나머지 pending 삭제)
            cursor = conn.execute("""
                DELETE FROM page_tasks
                WHERE status = 'pending' AND rowid NOT IN (
                    SELECT MIN(rowid) FROM page_tasks GROUP BY file_path
                )
            """)
            deleted_count += cursor.rowcount

            # 2. 동일 file_hash 중복: 이미 completed/needs_review가 있으면 pending 삭제
            cursor = conn.execute("""
                DELETE FROM page_tasks
                WHERE status = 'pending'
                  AND file_hash IS NOT NULL AND file_hash != ''
                  AND EXISTS (
                      SELECT 1 FROM page_tasks t2
                      WHERE t2.status IN ('completed', 'needs_review')
                        AND t2.file_hash = page_tasks.file_hash
                  )
            """)
            deleted_count += cursor.rowcount

            # 3. 동일 file_hash를 가진 복수의 pending 작업 중 최초 1건만 보존
            cursor = conn.execute("""
                DELETE FROM page_tasks
                WHERE status = 'pending'
                  AND file_hash IS NOT NULL AND file_hash != ''
                  AND rowid NOT IN (
                      SELECT MIN(rowid) FROM page_tasks
                      WHERE file_hash IS NOT NULL AND file_hash != ''
                      GROUP BY file_hash
                  )
            """)
            deleted_count += cursor.rowcount

            # 4. 동일 (issue_date, page_num) 중복: 이미 completed/needs_review가 있으면 pending 삭제
            cursor = conn.execute("""
                DELETE FROM page_tasks
                WHERE status = 'pending'
                  AND issue_date IS NOT NULL
                  AND page_num IS NOT NULL
                  AND EXISTS (
                      SELECT 1 FROM page_tasks t2
                      WHERE t2.status IN ('completed', 'needs_review')
                        AND t2.issue_date = page_tasks.issue_date
                        AND t2.page_num = page_tasks.page_num
                  )
            """)
            deleted_count += cursor.rowcount

            # 5. 동일 (issue_date, page_num)을 가진 복수의 pending 작업 중 최초 1건만 남기고 정리
            cursor = conn.execute("""
                DELETE FROM page_tasks
                WHERE status = 'pending'
                  AND issue_date IS NOT NULL
                  AND page_num IS NOT NULL
                  AND rowid NOT IN (
                      SELECT MIN(rowid) FROM page_tasks
                      WHERE issue_date IS NOT NULL AND page_num IS NOT NULL
                      GROUP BY issue_date, page_num
                  )
            """)
            deleted_count += cursor.rowcount
            conn.commit()

        return {"deleted_count": deleted_count}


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
