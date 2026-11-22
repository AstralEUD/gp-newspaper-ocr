from __future__ import annotations

from contextlib import contextmanager
import re
import sqlite3
import datetime
from pathlib import Path
from typing import Iterator, List, Dict, Any, Optional, Tuple
from pydantic import BaseModel


# 상위 폴더명이 아래 값이면 task_id에 포함하지 않음 (의미 없는 일반 폴더)
_GENERIC_PARENT_NAMES = {"input", ".", "data", "", "uploaded_temp"}
_IGNORED_GRANDPARENTS = _GENERIC_PARENT_NAMES | {"sample", "output_dataset", "tests", "tmp", "temp"}


def _strip_page_hash_suffix(file_hash: Optional[str]) -> str:
    if not file_hash:
        return ""
    return re.sub(r"_p\d+$", "", file_hash)


def _is_archive_grandparent(name: str, parent_name: str) -> bool:
    """중첩 폴더(예: 1988/01/1면.jpg)에서 상위 폴더명을 task_id에 포함할지 판별합니다."""
    if not name or name.lower() in _IGNORED_GRANDPARENTS:
        return False
    low = name.lower()
    if low.startswith(("pytest-", "tmp", "temp", "test_")):
        return False
    if re.match(r"^(1[89]\d{2}|20\d{2})(?:년)?$", name.strip()):
        return True
    if re.match(r"^(?:\d{1,2}|\d{1,2}월)$", parent_name.strip()):
        return True
    return False


def make_task_id(file_path: Path, root_dir: Optional[Path] = None) -> str:
    """
    파일 경로로부터 고유 작업 ID를 생성합니다.
    **모든 등록/상태 갱신 경로는 반드시 이 함수를 사용해야 합니다.**
    예: sample/1994.10.18(201호)/1면.jpg -> '1994.10.18(201호)_1면'
        1988/01/1면.jpg -> '1988_01_1면'
    """
    p = Path(file_path)
    if root_dir is not None:
        try:
            rel = p.resolve().relative_to(Path(root_dir).resolve())
            parts = [
                part for part in rel.parent.parts
                if part and part.lower() not in _GENERIC_PARENT_NAMES
            ]
            if parts:
                return f"{'_'.join(parts)}_{p.stem}"
            return p.stem
        except ValueError:
            pass

    parent_name = p.parent.name
    if parent_name and parent_name not in _GENERIC_PARENT_NAMES:
        grandparent_name = p.parent.parent.name
        if _is_archive_grandparent(grandparent_name, parent_name):
            return f"{grandparent_name}_{parent_name}_{p.stem}"
        return f"{parent_name}_{p.stem}"
    return p.stem


class PathHints(BaseModel):
    """파일/폴더 이름에서 추출한 신뢰 가능한 메타데이터 힌트"""
    issue_date: Optional[str] = None
    page_num: Optional[int] = None
    issue_number: Optional[int] = None
    issue_folder: Optional[str] = None
    is_spread: bool = False
    spread_end_page: Optional[int] = None
    variant_tag: Optional[str] = None


def parse_path_hints(file_path: Path) -> PathHints:
    """
    경로에서 발행일/면수/호수/펼침면/개정본 여부를 추출합니다.
    예: '1994.10.18(201호)/3면.jpg' -> 1994-10-18, 3면, 201호
        'pdf_extracted/1994.10.18(201호)/전체_p03.jpg' -> 1994-10-18, 3면, 201호
        '460/1.PDF' -> page_num=1, issue_number=460
        '471/4-5.PDF' -> page_num=4, is_spread=True, spread_end_page=5
    """
    p = Path(file_path)
    hints = PathHints(issue_folder=p.parent.name or None)
    stem = p.stem

    # 발행일: 파일명 -> 상위 폴더 순으로 탐색 (가장 가까운 값 우선)
    for part in [stem] + [anc.name for anc in p.parents][:3]:
        m = re.search(r"(1[89]\d{2}|20\d{2})[.\-_](\d{1,2})[.\-_](\d{1,2})", part)
        if m:
            y, mo, d = m.groups()
            if 1 <= int(mo) <= 12 and 1 <= int(d) <= 31:
                hints.issue_date = f"{y}-{int(mo):02d}-{int(d):02d}"
                break

    # 면수: 펼침면('10~11면', '4-5'), 통합본('448호 통합본_1'), '3면', '_p03', 순수 숫자('1.PDF') 순 판별
    m_spread_myeon = re.search(r"(\d{1,2})\s*[,\-_~]\s*(\d{1,2})\s*면", stem)
    if m_spread_myeon:
        p1, p2 = int(m_spread_myeon.group(1)), int(m_spread_myeon.group(2))
        if 1 <= p1 <= 64:
            hints.page_num = p1
            if p2 == p1 + 1 and p2 <= 64:
                hints.is_spread = True
                hints.spread_end_page = p2
    else:
        m = (
            re.search(r"(\d+)\s*면", stem)
            or re.search(r"(?:^|[_\-\s])[pP](\d{1,3})$", stem)
            or re.search(r"통합본[_\-\s]*(\d{1,2})(?:\b|$)", stem)
        )
        if m:
            cand_p = int(m.group(1))
            if 1 <= cand_p <= 64:
                hints.page_num = cand_p
        else:
            m_spread = re.match(r"^(\d{1,2})\s*[,\-_~]\s*(\d{1,2})(?:[,\-_~].*)?$", stem)
            if m_spread:
                p1, p2 = int(m_spread.group(1)), int(m_spread.group(2))
                if 1 <= p1 <= 64:
                    hints.page_num = p1
                    if p2 == p1 + 1 and p2 <= 64:
                        hints.is_spread = True
                        hints.spread_end_page = p2
                        if re.match(r"^\d{1,2}\s*[,\-_~]\s*\d{1,2}\s*[,\-_~]\s*\d+", stem):
                            hints.variant_tag = stem
                    else:
                        hints.variant_tag = stem
            else:
                m_num = re.match(r"^(\d{1,2})(?:[,\-_~].*)?$", stem)
                if m_num:
                    cand_p = int(m_num.group(1))
                    if 1 <= cand_p <= 64:
                        hints.page_num = cand_p

    # 호수: 1순위 명시적 '(\d+)호' (파일명->상위 폴더), 2순위 상위 폴더명의 순수 숫자 (파일명의 면번호 오인식 방지)
    for part in [stem] + [anc.name for anc in p.parents][:3]:
        m = re.search(r"(\d+)\s*호", part)
        if m:
            hints.issue_number = int(m.group(1))
            break
    if hints.issue_number is None:
        for anc_name in [anc.name for anc in p.parents][:3]:
            m_pure = re.match(r"^(\d{1,4})$", anc_name.strip())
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
    v2_phase: str = "pending"
    v2_staging_dir: Optional[str] = None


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
        conn.execute("PRAGMA temp_store = MEMORY")
        conn.execute("PRAGMA cache_size = -16000")
        return conn

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """트랜잭션 완료/예외 후에도 SQLite 커넥션을 반드시 close() 하여 핸들 누수를 방지합니다."""
        conn = self._get_connection()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connection() as conn:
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
            if "v2_phase" not in cols:
                conn.execute(
                    "ALTER TABLE page_tasks ADD COLUMN v2_phase TEXT NOT NULL DEFAULT 'pending'"
                )
            if "v2_staging_dir" not in cols:
                conn.execute("ALTER TABLE page_tasks ADD COLUMN v2_staging_dir TEXT")

            # 대용량 배치 중복 제거 및 조회 가속 인덱스
            conn.execute("CREATE INDEX IF NOT EXISTS idx_file_hash ON page_tasks(file_hash)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_issue_date_page ON page_tasks(issue_date, page_num)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_v2_phase ON page_tasks(v2_phase)")

            # 기존 v1에서 실제 산출물까지 완료된 지면은 v2_phase='completed'로 정합성 보정
            conn.execute(
                """
                UPDATE page_tasks
                SET v2_phase = 'completed'
                WHERE status = 'completed'
                  AND coalesce(v2_phase, 'pending') = 'pending'
                  AND output_dir IS NOT NULL
                  AND output_dir != ''
                """
            )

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
        from gp_newspaper_ocr.orchestrator.scanner import compute_fast_file_hash, is_ignored_input_path

        now = _now()
        inserted_count = 0
        with self._connection() as conn:
            existing_rows = conn.execute("SELECT file_path, file_hash, task_id FROM page_tasks").fetchall()
            existing_paths = {str(Path(r["file_path"]).resolve()).lower() for r in existing_rows if r["file_path"]}
            existing_hashes = {r["file_hash"] for r in existing_rows if r["file_hash"]}
            existing_base_hashes = {_strip_page_hash_suffix(h) for h in existing_hashes if h}
            existing_tids = {r["task_id"] for r in existing_rows if r["task_id"]}

            for p in file_paths:
                p = Path(p)
                if not p.exists() or not p.is_file() or is_ignored_input_path(p):
                    continue

                norm_p = str(p.resolve()).lower()
                tid = make_task_id(p)
                hints = parse_path_hints(p)

                # 다중 페이지 PDF 감지 (파일명 숫자 힌트 여부와 무관하게 실제 2페이지 이상이면 전 면 분할 등록)
                is_multi_page = False
                pdf_page_count = 1
                if p.suffix.lower() == ".pdf":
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
                    if f_hash and f_hash in existing_base_hashes and norm_p not in existing_paths:
                        # 동일한 다중 페이지 PDF 내용(해시)이 다른 경로로 이미 등록됨
                        continue
                    for page_i in range(1, pdf_page_count + 1):
                        sub_tid = f"{tid}_p{page_i:02d}"
                        if sub_tid in existing_tids:
                            continue
                        page_hash = f"{f_hash}_p{page_i:02d}" if f_hash else None
                        cursor = conn.execute(
                            """
                            INSERT OR IGNORE INTO page_tasks
                            (task_id, file_path, file_hash, issue_date, page_num, status, retry_count, created_at, updated_at)
                            VALUES (?, ?, ?, ?, ?, 'pending', 0, ?, ?)
                            """,
                            (sub_tid, str(p.resolve()), page_hash, hints.issue_date, page_i, now, now),
                        )
                        if cursor.rowcount > 0:
                            inserted_count += 1
                            existing_tids.add(sub_tid)
                            if page_hash:
                                existing_hashes.add(page_hash)
                    existing_paths.add(norm_p)
                    if f_hash:
                        existing_base_hashes.add(f_hash)
                    continue

                if norm_p in existing_paths or tid in existing_tids:
                    continue

                f_hash = compute_fast_file_hash(p)
                if f_hash and (f_hash in existing_hashes or f_hash in existing_base_hashes):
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
                        existing_base_hashes.add(f_hash)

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

        with self._connection() as conn:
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
        """파일을 (없으면) 등록하고 실제 DB에 존재하는 task_id를 반환합니다."""
        p = Path(file_path)
        self.register_files([p])
        tid = make_task_id(p)
        if self.get_task(tid) is not None:
            return tid
        first_page_tid = f"{tid}_p01"
        if self.get_task(first_page_tid) is not None:
            return first_page_tid
        return tid

    def get_task(self, task_id: str) -> Optional[TaskRecord]:
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM page_tasks WHERE task_id = ?", (task_id,)).fetchone()
            return TaskRecord(**dict(row)) if row else None

    def find_task_by_output_dir(self, output_dir: Path) -> Optional[TaskRecord]:
        with self._connection() as conn:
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
        with self._connection() as conn:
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
        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [TaskRecord(**dict(r)) for r in rows]

    def get_tasks_by_status(self, statuses: List[str], limit: int = 5000) -> List[TaskRecord]:
        placeholders = ",".join("?" for _ in statuses)
        with self._connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM page_tasks WHERE status IN ({placeholders}) ORDER BY updated_at DESC LIMIT ?",
                (*statuses, limit),
            ).fetchall()
            return [TaskRecord(**dict(r)) for r in rows]

    def get_all_tasks(self, limit: int = 100, offset: int = 0) -> List[TaskRecord]:
        """작업 목록을 페이지 단위로 조회합니다."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM page_tasks ORDER BY updated_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
            return [TaskRecord(**dict(r)) for r in rows]

    def query_tasks(
        self,
        statuses: Optional[List[str]] = None,
        search: Optional[str] = None,
        require_output_dir: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> Tuple[List[TaskRecord], int]:
        """상태·검색어·산출물 존재 여부로 필터링된 작업 목록과 전체 일치 건수를 반환합니다."""
        where_clauses: List[str] = []
        params: List[Any] = []

        if statuses:
            placeholders = ",".join("?" for _ in statuses)
            where_clauses.append(f"status IN ({placeholders})")
            params.extend(statuses)

        if require_output_dir:
            where_clauses.append("output_dir IS NOT NULL AND output_dir != ''")

        if search and search.strip():
            q = f"%{search.strip()}%"
            where_clauses.append(
                "(task_id LIKE ? OR issue_date LIKE ? OR file_path LIKE ? OR coalesce(review_notes, '') LIKE ? OR coalesce(error_message, '') LIKE ?)"
            )
            params.extend([q, q, q, q, q])

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        with self._connection() as conn:
            cnt_row = conn.execute(f"SELECT COUNT(*) AS cnt FROM page_tasks {where_sql}", params).fetchone()
            total_count = int(cnt_row["cnt"]) if cnt_row else 0

            rows = conn.execute(
                f"SELECT * FROM page_tasks {where_sql} ORDER BY updated_at DESC LIMIT ? OFFSET ?",
                (*params, int(limit), int(offset)),
            ).fetchall()
            return [TaskRecord(**dict(r)) for r in rows], total_count

    def bulk_update_status_by_current_status(self, from_status: str, to_status: str) -> int:
        """지정 상태의 모든 작업을 개수 제한 없이 목표 상태로 일괄 전환합니다."""
        now = _now()
        with self._connection() as conn:
            cursor = conn.execute(
                "UPDATE page_tasks SET status = ?, updated_at = ? WHERE status = ?",
                (to_status, now, from_status),
            )
            conn.commit()
            return cursor.rowcount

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
        effective_clear_error = clear_error or (status in {"completed", "processing"} and error_message is None)
        clear_review_notes = (status == "completed" and review_notes is None)
        with self._connection() as conn:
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
                        review_notes = CASE WHEN ? THEN NULL WHEN ? THEN ? ELSE review_notes END,
                        issue_date = coalesce(?, issue_date),
                        page_num = coalesce(?, page_num),
                        output_dir = coalesce(?, output_dir),
                        updated_at = ?
                    WHERE task_id = ?
                    """,
                    (
                        status,
                        1 if effective_clear_error else 0, error_message,
                        1 if clear_review_notes else 0,
                        1 if review_notes is not None else 0, review_notes,
                        issue_date, page_num, output_dir, now, task_id,
                    ),
                )
            conn.commit()
            return cursor.rowcount > 0

    def reset_failed_tasks(self) -> int:
        """실패한 작업들을 다시 pending 상태로 재설정합니다."""
        with self._connection() as conn:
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
        with self._connection() as conn:
            cursor = conn.execute(
                "UPDATE page_tasks SET status = 'pending', updated_at = ? WHERE status = 'processing'",
                (_now(),),
            )
            conn.commit()
            return cursor.rowcount

    def get_task_by_id(self, task_id: str) -> Optional[TaskRecord]:
        """특정 task_id에 해당하는 작업 기록을 조회합니다."""
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM page_tasks WHERE task_id = ?", (task_id,)).fetchone()
            return TaskRecord(**dict(row)) if row else None

    def remove_tasks(self, task_ids: List[str]) -> int:
        """지정된 task_id 목록을 데이터베이스에서 삭제합니다."""
        if not task_ids:
            return 0
        placeholders = ",".join("?" for _ in task_ids)
        with self._connection() as conn:
            cursor = conn.execute(
                f"DELETE FROM page_tasks WHERE task_id IN ({placeholders})",
                tuple(task_ids),
            )
            conn.commit()
            return cursor.rowcount

    def purge_all_tasks(self, status: Optional[str] = None) -> int:
        """데이터베이스의 작업들을 초기화/삭제합니다. status가 None이면 전체 초기화."""
        with self._connection() as conn:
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
        with self._connection() as conn:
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
        with self._connection() as conn:
            # 1. 동일 (file_path, page_num) 중복 (다중 페이지 PDF의 각 면은 보존하고 진짜 중복만 정리)
            cursor = conn.execute("""
                DELETE FROM page_tasks
                WHERE status = 'pending' AND rowid NOT IN (
                    SELECT MIN(rowid) FROM page_tasks GROUP BY file_path, coalesce(page_num, 0)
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
            #    (단, 서로 다른 유효 file_hash를 가진 개정본 variant_tag 파일은 보호)
            dup_completed_rows = conn.execute("""
                SELECT p.rowid AS rid, p.file_path, p.file_hash, p.issue_date, p.page_num
                FROM page_tasks p
                WHERE p.status = 'pending'
                  AND p.issue_date IS NOT NULL
                  AND p.page_num IS NOT NULL
                  AND EXISTS (
                      SELECT 1 FROM page_tasks t2
                      WHERE t2.status IN ('completed', 'needs_review')
                        AND t2.issue_date = p.issue_date
                        AND t2.page_num = p.page_num
                  )
            """).fetchall()
            rids_rule4: List[int] = []
            for r in dup_completed_rows:
                p_obj = Path(r["file_path"]) if r["file_path"] else None
                is_variant = bool(p_obj and parse_path_hints(p_obj).variant_tag)
                if is_variant and r["file_hash"]:
                    same_hash_done = conn.execute(
                        """
                        SELECT 1 FROM page_tasks t2
                        WHERE t2.status IN ('completed', 'needs_review')
                          AND t2.issue_date = ? AND t2.page_num = ?
                          AND t2.file_hash = ?
                        LIMIT 1
                        """,
                        (r["issue_date"], r["page_num"], r["file_hash"]),
                    ).fetchone()
                    if not same_hash_done:
                        continue
                rids_rule4.append(int(r["rid"]))
            if rids_rule4:
                placeholders = ",".join("?" for _ in rids_rule4)
                cursor = conn.execute(f"DELETE FROM page_tasks WHERE rowid IN ({placeholders})", tuple(rids_rule4))
                deleted_count += cursor.rowcount

            # 5. 동일 (issue_date, page_num)을 가진 복수의 pending 작업 중 안전 정리:
            #    서로 다른 출처 폴더나 개정본(3-1.PDF 등)의 무음 삭제를 막기 위해
            #    동일 부모 폴더 내 완전 중복(비변형)이거나 해시가 비어 있는 더미 항목만 정리
            conflict_groups = conn.execute("""
                SELECT issue_date, page_num
                FROM page_tasks
                WHERE issue_date IS NOT NULL AND page_num IS NOT NULL
                GROUP BY issue_date, page_num
                HAVING COUNT(*) > 1
            """).fetchall()
            rids_rule5: List[int] = []
            for cg in conflict_groups:
                grp_rows = conn.execute(
                    """
                    SELECT rowid AS rid, file_path, file_hash, status
                    FROM page_tasks
                    WHERE issue_date = ? AND page_num = ?
                    ORDER BY rowid ASC
                    """,
                    (cg["issue_date"], cg["page_num"]),
                ).fetchall()
                kept = grp_rows[0]
                kept_parent = str(Path(kept["file_path"]).parent).lower() if kept["file_path"] else ""
                kept_hash = kept["file_hash"] or ""
                for cand in grp_rows[1:]:
                    if cand["status"] != "pending":
                        continue
                    cand_path = Path(cand["file_path"]) if cand["file_path"] else None
                    cand_parent = str(cand_path.parent).lower() if cand_path else ""
                    cand_hash = cand["file_hash"] or ""
                    if not cand_hash or not kept_hash:
                        rids_rule5.append(int(cand["rid"]))
                    elif cand_hash == kept_hash:
                        rids_rule5.append(int(cand["rid"]))
                    elif cand_parent == kept_parent and cand_path and not parse_path_hints(cand_path).variant_tag:
                        rids_rule5.append(int(cand["rid"]))
            if rids_rule5:
                placeholders = ",".join("?" for _ in rids_rule5)
                cursor = conn.execute(f"DELETE FROM page_tasks WHERE rowid IN ({placeholders})", tuple(rids_rule5))
                deleted_count += cursor.rowcount

            # 6. 동일 폴더에 개별 면 파일(2건 이상)이 존재하는 pending '통합본' 작업 정리
            from gp_newspaper_ocr.config import settings
            if getattr(settings, "skip_merged_pdf_when_pages_exist", True):
                merged_pending = conn.execute("""
                    SELECT rowid AS rid, file_path
                    FROM page_tasks
                    WHERE status = 'pending' AND file_path LIKE '%통합본%'
                """).fetchall()
                rids_rule6: List[int] = []
                for mr in merged_pending:
                    fp = Path(mr["file_path"]) if mr["file_path"] else None
                    if fp and fp.parent.is_dir():
                        sibling_cnt = sum(
                            1 for sib in fp.parent.iterdir()
                            if sib.is_file()
                            and sib.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".pdf"}
                            and "통합본" not in sib.stem
                        )
                        if sibling_cnt >= 2:
                            rids_rule6.append(int(mr["rid"]))
                if rids_rule6:
                    placeholders = ",".join("?" for _ in rids_rule6)
                    cursor = conn.execute(f"DELETE FROM page_tasks WHERE rowid IN ({placeholders})", tuple(rids_rule6))
                    deleted_count += cursor.rowcount
            conn.commit()

        return {"deleted_count": deleted_count}

    # ------------------------------------------------------------------
    # v2 순차 배치 단계 관리
    # ------------------------------------------------------------------
    def get_tasks_for_v2_phase(
        self,
        target_phase: str,
        limit: Optional[int] = None,
    ) -> List[TaskRecord]:
        """v2 파이프라인의 특정 단계('1a', '1b', '2a', '2b', '3') 실행 대상 작업을 조회합니다."""
        phase_key = str(target_phase).strip().lower()
        phase_map = {
            "1a": "pending",
            "1b": "stage1a_done",
            "2a": "stage1b_done",
            "2b": "stage2a_done",
            "3": "stage2b_done",
        }
        if phase_key not in phase_map:
            raise ValueError(f"Unsupported v2 target_phase: {target_phase!r}")

        required_v2_phase = phase_map[phase_key]
        query = (
            "SELECT * FROM page_tasks "
            "WHERE coalesce(v2_phase, 'pending') = ? "
            "AND status NOT IN ('completed', 'needs_review', 'failed', 'processing') "
            "ORDER BY created_at ASC"
        )

        params: Tuple[Any, ...] = (required_v2_phase,)
        if limit is not None:
            query += " LIMIT ?"
            params = (required_v2_phase, max(0, int(limit)))

        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [TaskRecord(**dict(r)) for r in rows]

    def set_v2_phase_status(
        self,
        task_id: str,
        v2_phase: str,
        staging_dir: Optional[str] = None,
    ) -> None:
        """지정 작업의 v2 단계 상태(v2_phase) 및 스테이징 디렉토리 경로를 갱신합니다."""
        now = _now()
        with self._connection() as conn:
            conn.execute(
                """
                UPDATE page_tasks
                SET v2_phase = ?,
                    v2_staging_dir = coalesce(?, v2_staging_dir),
                    updated_at = ?
                WHERE task_id = ?
                """,
                (v2_phase, staging_dir, now, task_id),
            )
            conn.commit()

    def get_v2_phase_stats(self) -> Dict[str, int]:
        """v2 단계별(v2_phase) 작업 건수 통계를 반환합니다."""
        stats: Dict[str, int] = {
            "pending": 0,
            "stage1a_done": 0,
            "stage1b_done": 0,
            "stage2a_done": 0,
            "stage2b_done": 0,
            "completed": 0,
        }
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT coalesce(v2_phase, 'pending') AS v2_phase, COUNT(*) AS count "
                "FROM page_tasks GROUP BY coalesce(v2_phase, 'pending')"
            ).fetchall()
            for r in rows:
                stats[str(r["v2_phase"])] = int(r["count"])
        return stats

    def reset_v2_phase(
        self,
        from_phase: Optional[str] = None,
        to_phase: str = "pending",
        task_ids: Optional[List[str]] = None,
    ) -> int:
        """지정된 v2 단계 또는 task_id 목록의 v2_phase를 목표 단계로 재설정합니다."""
        valid_phases = {
            "pending",
            "stage1a_done",
            "stage1b_done",
            "stage2a_done",
            "stage2b_done",
            "completed",
        }
        norm_to = str(to_phase).strip() if to_phase is not None else ""
        if norm_to not in valid_phases:
            raise ValueError(
                f"Unsupported v2 to_phase: {to_phase!r}. Must be one of {sorted(valid_phases)}"
            )

        clean_ids = [str(tid).strip() for tid in (task_ids or []) if str(tid).strip()]
        if task_ids is not None and not clean_ids:
            return 0

        where_clauses: List[str] = []
        where_params: List[Any] = []
        if clean_ids:
            placeholders = ",".join("?" for _ in clean_ids)
            where_clauses.append(f"task_id IN ({placeholders})")
            where_params.extend(clean_ids)
        if from_phase is not None:
            norm_from = str(from_phase).strip()
            if norm_from and norm_from.lower() != "all":
                where_clauses.append("coalesce(v2_phase, 'pending') = ?")
                where_params.append(norm_from)

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        now = _now()

        with self._connection() as conn:
            if norm_to != "completed":
                cursor = conn.execute(
                    f"""
                    UPDATE page_tasks
                    SET v2_phase = ?,
                        status = CASE
                            WHEN status IN ('completed', 'needs_review', 'failed', 'processing') THEN 'pending'
                            ELSE status
                        END,
                        error_message = CASE
                            WHEN status IN ('completed', 'needs_review', 'failed', 'processing') THEN NULL
                            ELSE error_message
                        END,
                        updated_at = ?
                    {where_sql}
                    """,
                    (norm_to, now, *where_params),
                )
            else:
                cursor = conn.execute(
                    f"""
                    UPDATE page_tasks
                    SET v2_phase = ?,
                        updated_at = ?
                    {where_sql}
                    """,
                    (norm_to, now, *where_params),
                )
            conn.commit()
            return int(cursor.rowcount)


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
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO api_usage (task_id, call_type, model, prompt_tokens, output_tokens, total_tokens, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (task_id, call_type, model, int(prompt_tokens), int(output_tokens), int(total_tokens), _now()),
            )
            conn.commit()

    def get_usage_summary(self) -> Dict[str, Any]:
        """호출 유형별·모델별 누적 토큰 사용량 및 지면당 평균을 반환합니다."""
        with self._connection() as conn:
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

            model_rows = conn.execute(
                """
                SELECT coalesce(model, 'unknown') AS model, COUNT(*) AS calls,
                       SUM(prompt_tokens) AS prompt_tokens,
                       SUM(output_tokens) AS output_tokens,
                       SUM(total_tokens) AS total_tokens
                FROM api_usage GROUP BY coalesce(model, 'unknown')
                """
            ).fetchall()
            by_model = {r["model"]: dict(r) for r in model_rows}

            pages_row = conn.execute(
                "SELECT COUNT(DISTINCT task_id) AS pages FROM api_usage WHERE task_id IS NOT NULL"
            ).fetchone()

        prompt = sum((v["prompt_tokens"] or 0) for v in by_type.values())
        output = sum((v["output_tokens"] or 0) for v in by_type.values())
        total = sum((v["total_tokens"] or 0) for v in by_type.values())
        pages = pages_row["pages"] if pages_row else 0
        return {
            "by_type": by_type,
            "by_model": by_model,
            "prompt_tokens": prompt,
            "output_tokens": output,
            "total_tokens": total,
            "pages": pages,
            "avg_total_tokens_per_page": (total / pages) if pages else 0,
        }

    def estimate_usage_cost(
        self,
        price_input_per_1m: float = 0.0,
        price_output_per_1m: float = 0.0,
        usage_summary: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """유료 모델과 무료 모델(K-EXAONE/Mock)을 구분하여 예상 API 비용(USD)을 산출합니다."""
        summary = usage_summary or self.get_usage_summary()
        by_model = summary.get("by_model") or {}

        paid_prompt = 0
        paid_output = 0
        free_tokens = 0

        if by_model:
            for model_name, m_stats in by_model.items():
                low = str(model_name).lower()
                p_tok = int(m_stats.get("prompt_tokens") or 0)
                o_tok = int(m_stats.get("output_tokens") or 0)
                t_tok = int(m_stats.get("total_tokens") or (p_tok + o_tok))
                if (
                    "exaone" in low
                    or "mock" in low
                    or low.startswith("ollama/")
                    or low.endswith(":free")
                    or low.startswith(("qwen/", "paddlepaddle/", "lgai-exaone/", "naver-hyperclovax/"))
                ):
                    free_tokens += t_tok
                else:
                    paid_prompt += p_tok
                    paid_output += o_tok
        else:
            paid_prompt = int(summary.get("prompt_tokens") or 0)
            paid_output = int(summary.get("output_tokens") or 0)

        in_cost = (paid_prompt / 1_000_000.0) * max(0.0, float(price_input_per_1m or 0.0))
        out_cost = (paid_output / 1_000_000.0) * max(0.0, float(price_output_per_1m or 0.0))
        return {
            "paid_prompt_tokens": paid_prompt,
            "paid_output_tokens": paid_output,
            "free_tokens": free_tokens,
            "input_cost_usd": round(in_cost, 6),
            "output_cost_usd": round(out_cost, 6),
            "total_cost_usd": round(in_cost + out_cost, 6),
        }
