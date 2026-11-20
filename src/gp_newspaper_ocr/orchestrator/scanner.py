from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Set, Tuple
from pydantic import BaseModel, Field, ConfigDict

from gp_newspaper_ocr.orchestrator.db import (
    CheckpointDatabase,
    make_task_id,
    parse_path_hints,
    PathHints,
    _strip_page_hash_suffix,
)


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".pdf"}
_IGNORED_FILE_NAMES = {"thumbs.db", "desktop.ini"}


_IGNORED_DIR_NAMES = {
    "__macosx",
    ".git",
    ".svn",
    ".hg",
    ".trashes",
    ".spotlight-v100",
    ".fseventsd",
    ".temporaryitems",
}


def is_ignored_input_path(path: Path, root_dir: Optional[Path] = None) -> bool:
    """macOS AppleDouble(._*), .DS_Store, __MACOSX, 시스템 숨김 파일/폴더 여부를 판별합니다."""
    p = Path(path)
    name = p.name
    if not name or name.startswith(".") or name.lower() in _IGNORED_FILE_NAMES:
        return True

    if root_dir is not None:
        try:
            parts = p.resolve().relative_to(Path(root_dir).resolve()).parent.parts
        except ValueError:
            parts = p.parent.parts
    else:
        parts = p.parent.parts

    for part in parts:
        if part in {"", ".", ".."}:
            continue
        if part.lower() in _IGNORED_DIR_NAMES:
            return True
        if root_dir is not None and part.startswith("."):
            return True
    return False


_FILE_HASH_CACHE: Dict[Tuple[str, float, int], str] = {}


def compute_fast_file_hash(file_path: Path, max_bytes: int = 1024 * 1024) -> str:
    """
    파일의 빠른 SHA-256 해시를 계산합니다.
    (파일 경로, 수정 시각, 파일 크기) 기반으로 메모리 캐싱하여 대용량 폴더 반복 스캔을 0.05초 수준으로 가속합니다.
    """
    p = Path(file_path)
    if not p.exists() or not p.is_file():
        return ""
    try:
        st = p.stat()
        if st.st_size == 0:
            return ""

        cache_key = (str(p.resolve()).lower(), st.st_mtime, st.st_size)
        if cache_key in _FILE_HASH_CACHE:
            return _FILE_HASH_CACHE[cache_key]

        size = st.st_size
        h = hashlib.sha256()
        h.update(str(size).encode())

        with open(p, "rb") as f:
            if size <= max_bytes * 2:
                h.update(f.read())
            else:
                h.update(f.read(max_bytes))
                f.seek(max(0, size - max_bytes))
                h.update(f.read(max_bytes))
        digest = h.hexdigest()
        _FILE_HASH_CACHE[cache_key] = digest
        return digest
    except Exception:
        return ""


class ScannedFileInfo(BaseModel):
    """자동 감지된 신문 파일 정보"""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    file_path: str
    file_name: str
    parent_folder: str
    task_id: str
    extension: str
    file_size_bytes: int
    file_size_mb: float
    file_hash: str
    is_pdf: bool = False
    pdf_page_count: Optional[int] = None
    hints: Any = Field(default_factory=PathHints)
    status: str = "new"  # 'new' (미등록), 'registered' (DB 등록됨), 'duplicate' (중복 감지)
    duplicate_reason: Optional[str] = None


class FolderScanSummary(BaseModel):
    """폴더 자동 감지 및 중복 분석 종합 결과"""
    target_directory: str
    total_files_count: int = 0
    new_files_count: int = 0
    registered_files_count: int = 0
    duplicate_files_count: int = 0
    pdf_files_count: int = 0
    total_size_mb: float = 0.0
    new_files: List[ScannedFileInfo] = Field(default_factory=list)
    registered_files: List[ScannedFileInfo] = Field(default_factory=list)
    duplicate_files: List[ScannedFileInfo] = Field(default_factory=list)


def scan_and_analyze_directory(
    target_dir: Path,
    db: Optional[CheckpointDatabase] = None,
) -> FolderScanSummary:
    """
    지정된 디렉토리(예: data/input)를 정밀 스캔하여
    1) 신규 미등록 지면, 2) 이미 등록/완료된 지면, 3) 중복 지면(내용/해시/ID 일치)을 자동 분류합니다.
    """
    target_dir = Path(target_dir)
    if not target_dir.exists() or not target_dir.is_dir():
        return FolderScanSummary(target_directory=str(target_dir))

    # DB에 등록된 모든 파일 및 task_id 조회
    db_task_map: Dict[str, Any] = {}
    db_path_map: Dict[str, Any] = {}
    seen_hashes: Dict[str, Path] = {}
    seen_task_ids: Dict[str, Path] = {}

    if db:
        tasks = db.get_all_tasks(limit=50000)
        for t in tasks:
            db_task_map[t.task_id] = t
            try:
                norm_p = str(Path(t.file_path).resolve()).lower()
                db_path_map[norm_p] = t
                if t.file_hash:
                    seen_hashes[t.file_hash] = Path(t.file_path)
                    base_h = _strip_page_hash_suffix(t.file_hash)
                    if base_h:
                        seen_hashes.setdefault(base_h, Path(t.file_path))
            except Exception:
                pass

    found_paths = sorted([
        p for p in target_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in VALID_EXTENSIONS
        and not is_ignored_input_path(p, root_dir=target_dir)
    ])

    from gp_newspaper_ocr.config import settings
    skip_merged = bool(getattr(settings, "skip_merged_pdf_when_pages_exist", True))
    non_merged_counts_by_dir: Dict[Path, int] = {}
    if skip_merged:
        for fp in found_paths:
            if "통합본" not in fp.stem:
                non_merged_counts_by_dir[fp.parent] = non_merged_counts_by_dir.get(fp.parent, 0) + 1

    summary = FolderScanSummary(
        target_directory=str(target_dir),
        total_files_count=len(found_paths),
    )

    for p in found_paths:
        ext = p.suffix.lower()
        size_bytes = p.stat().st_size
        size_mb = round(size_bytes / (1024 * 1024), 2)
        summary.total_size_mb += size_mb

        is_pdf = (ext == ".pdf")
        if is_pdf:
            summary.pdf_files_count += 1

        tid = make_task_id(p)
        hints = parse_path_hints(p)
        norm_curr_p = str(p.resolve()).lower()

        # 이미 DB에 등록된 파일인 경우 초고속 패스 (무거운 PDF 파싱 및 파일 전체 해싱 스킵)
        if norm_curr_p in db_path_map or tid in db_task_map:
            summary.registered_files_count += 1
            ex_t = db_path_map.get(norm_curr_p) or db_task_map.get(tid)
            f_h = getattr(ex_t, "file_hash", "") or ""
            if not f_h:
                f_h = compute_fast_file_hash(p)
            if f_h:
                seen_hashes[f_h] = p
                base_h = _strip_page_hash_suffix(f_h)
                if base_h:
                    seen_hashes.setdefault(base_h, p)
            seen_task_ids[tid] = p
            if len(summary.registered_files) < 100:
                summary.registered_files.append(
                    ScannedFileInfo(
                        file_path=str(p.resolve()),
                        file_name=p.name,
                        parent_folder=p.parent.name,
                        task_id=tid,
                        extension=ext,
                        file_size_bytes=size_bytes,
                        file_size_mb=size_mb,
                        file_hash=f_h,
                        is_pdf=is_pdf,
                        pdf_page_count=None,
                        hints=hints,
                        status="registered",
                    )
                )
            continue

        pdf_pages = None
        if is_pdf:
            try:
                import pypdfium2 as pdfium
                doc = pdfium.PdfDocument(str(p))
                try:
                    pdf_pages = len(doc)
                finally:
                    doc.close()
            except Exception:
                pass

        f_hash = compute_fast_file_hash(p)

        # 중복 여부 판정
        is_dup = False
        dup_reason = None

        if skip_merged and "통합본" in p.stem and non_merged_counts_by_dir.get(p.parent, 0) >= 2:
            is_dup = True
            dup_reason = "동일 폴더에 개별 면 파일이 존재하여 통합본 제외"
        elif f_hash and f_hash in seen_hashes:
            is_dup = True
            first_p = seen_hashes[f_hash]
            dup_reason = f"동일한 파일 내용(해시 일치) 이미 감지됨: '{first_p.name}'"
        elif tid in seen_task_ids:
            is_dup = True
            first_p = seen_task_ids[tid]
            dup_reason = f"동일한 작업 ID 중복: '{first_p.name}' ({tid})"
        else:
            if f_hash:
                seen_hashes[f_hash] = p
            seen_task_ids[tid] = p

        # DB 등록 여부 판정
        is_db_registered = False
        if not is_dup:
            if norm_curr_p in db_path_map:
                is_db_registered = True
            elif tid in db_task_map:
                existing_t = db_task_map[tid]
                if existing_t.file_path and Path(existing_t.file_path).resolve() != p.resolve():
                    is_dup = True
                    dup_reason = f"DB에 이미 다른 경로로 동일 지면 등록됨: '{existing_t.file_path}'"
                else:
                    is_db_registered = True

        status = "duplicate" if is_dup else ("registered" if is_db_registered else "new")

        item = ScannedFileInfo(
            file_path=str(p.resolve()),
            file_name=p.name,
            parent_folder=p.parent.name,
            task_id=tid,
            extension=ext,
            file_size_bytes=size_bytes,
            file_size_mb=size_mb,
            file_hash=f_hash,
            is_pdf=is_pdf,
            pdf_page_count=pdf_pages,
            hints=hints,
            status=status,
            duplicate_reason=dup_reason,
        )

        if status == "new":
            summary.new_files.append(item)
            summary.new_files_count += 1
        elif status == "registered":
            summary.registered_files.append(item)
            summary.registered_files_count += 1
        else:
            summary.duplicate_files.append(item)
            summary.duplicate_files_count += 1

    summary.total_size_mb = round(summary.total_size_mb, 2)
    return summary
