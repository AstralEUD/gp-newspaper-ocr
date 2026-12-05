from __future__ import annotations

import hashlib
import json
import logging
import os
import shlex
import shutil
import sqlite3
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from gp_newspaper_ocr.extractor.image_utils import sanitize_filename
from gp_newspaper_ocr.v2.providers import CloudGPUProvider

logger = logging.getLogger(__name__)

_SQLITE_MAGIC = b"SQLite format 3\x00"
_SQLITE_SUFFIXES = {".sqlite", ".sqlite3", ".db"}
_V2_PHASE_RANK = {
    "pending": 0,
    "stage1a_done": 1,
    "stage1b_done": 2,
    "stage2a_done": 3,
    "stage2b_done": 4,
    "completed": 5,
}
_STATUS_RANK = {
    "pending": 0,
    "processing": 1,
    "failed": 2,
    "needs_review": 3,
    "completed": 4,
}


def has_zstandard() -> bool:
    """Return True if the `zstandard` compression package is importable."""
    try:
        import zstandard  # noqa: F401

        return True
    except ImportError:
        return False


class SyncDeltaPlan(BaseModel):
    """Incremental file transfer plan comparing local and remote manifests."""

    new_files: List[str] = Field(default_factory=list)
    modified_files: List[str] = Field(default_factory=list)
    unchanged_count: int = 0
    total_bytes_to_transfer: int = 0


class SyncExecutionResult(BaseModel):
    """Summary returned after pushing to or pulling from a remote GPU workspace."""

    direction: Literal["push", "pull"]
    files_transferred: int = 0
    bytes_transferred: int = 0
    archive_path: Optional[str] = None
    db_synced: bool = False
    duration_sec: float = 0.0
    warnings: List[str] = Field(default_factory=list)


def _validate_safe_relpath(raw_path: str) -> str:
    """Validate and normalize an archive member path, rejecting traversal or absolute paths."""
    if "\x00" in (raw_path or ""):
        raise ValueError(f"Null byte in archive member path is forbidden: {raw_path!r}")
    normalized = (raw_path or "").replace("\\", "/").strip()
    if not normalized:
        raise ValueError("Archive member path cannot be empty.")
    if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
        raise ValueError(f"Absolute archive member path is forbidden: {raw_path!r}")
    posix_path = PurePosixPath(normalized)
    if posix_path.is_absolute():
        raise ValueError(f"Absolute archive member path is forbidden: {raw_path!r}")
    parts = [part for part in posix_path.parts if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise ValueError(f"Unsafe path traversal in archive member: {raw_path!r}")
    return "/".join(parts)


def _is_sqlite_candidate(path: Path) -> bool:
    if path.suffix.lower() in _SQLITE_SUFFIXES:
        return True
    if not path.is_file():
        return False
    try:
        with path.open("rb") as fh:
            return fh.read(len(_SQLITE_MAGIC)) == _SQLITE_MAGIC
    except OSError:
        return False


def _safe_sqlite_backup(src_db: Path, dst_db: Path) -> None:
    """Create a transactionally consistent SQLite snapshot using `sqlite3.Connection.backup`."""
    src_path = Path(src_db)
    if not src_path.is_file():
        raise FileNotFoundError(f"Source SQLite database not found: {src_path}")
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    # Remove stale WAL/SHM sidecars if we are writing a fresh target file.
    for sidecar in (Path(f"{dst_db}-wal"), Path(f"{dst_db}-shm"), Path(f"{dst_db}-journal")):
        if sidecar.exists():
            try:
                sidecar.unlink()
            except OSError:
                pass

    src_conn = sqlite3.connect(str(src_path), timeout=30.0)
    try:
        dst_conn = sqlite3.connect(str(dst_db), timeout=30.0)
        try:
            src_conn.backup(dst_conn)
        finally:
            try:
                dst_conn.close()
            except Exception:
                pass
    finally:
        try:
            src_conn.close()
        except Exception:
            pass


def _merge_sqlite_db_into_target(src_db: Path, dst_db: Path) -> None:
    """Merge `src_db` into `dst_db` preserving more-advanced v2_phase/status rows and api_usage."""
    src_path = Path(src_db)
    if not src_path.is_file():
        raise FileNotFoundError(f"Source SQLite database not found: {src_path}")
    if not dst_db.is_file() or dst_db.stat().st_size == 0:
        _safe_sqlite_backup(src_path, dst_db)
        return

    src_conn = sqlite3.connect(str(src_path), timeout=30.0)
    src_conn.row_factory = sqlite3.Row
    dst_conn: Optional[sqlite3.Connection] = None
    should_backup = False
    try:
        dst_conn = sqlite3.connect(str(dst_db), timeout=30.0)
        dst_conn.row_factory = sqlite3.Row
        src_tables = {
            r["name"]
            for r in src_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        dst_tables = {
            r["name"]
            for r in dst_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "page_tasks" not in src_tables:
            # Never overwrite an initialized target DB with an empty/uninitialized source DB.
            if "page_tasks" in dst_tables or dst_tables:
                return
            if src_tables:
                should_backup = True
                return
            return
        if "page_tasks" not in dst_tables:
            should_backup = True
            return

        src_cols = [r["name"] for r in src_conn.execute("PRAGMA table_info(page_tasks)").fetchall()]
        dst_col_set = {r["name"] for r in dst_conn.execute("PRAGMA table_info(page_tasks)").fetchall()}
        common_cols = [c for c in src_cols if c in dst_col_set]
        if "task_id" in common_cols:
            col_list = ", ".join(common_cols)
            placeholders = ", ".join("?" for _ in common_cols)
            non_pk_cols = [c for c in common_cols if c != "task_id"]
            update_assign = ", ".join(f"{c} = ?" for c in non_pk_cols)

            dst_rows = {
                str(r["task_id"]): dict(r)
                for r in dst_conn.execute(f"SELECT {col_list} FROM page_tasks").fetchall()
            }
            for sr in src_conn.execute(f"SELECT {col_list} FROM page_tasks").fetchall():
                sdict = dict(sr)
                tid = str(sdict["task_id"])
                ddict = dst_rows.get(tid)
                if ddict is None:
                    dst_conn.execute(
                        f"INSERT INTO page_tasks ({col_list}) VALUES ({placeholders})",
                        tuple(sdict[c] for c in common_cols),
                    )
                    continue

                s_key = (
                    _V2_PHASE_RANK.get(str(sdict.get("v2_phase") or "pending"), 0),
                    _STATUS_RANK.get(str(sdict.get("status") or "pending"), 0),
                    str(sdict.get("updated_at") or ""),
                )
                d_key = (
                    _V2_PHASE_RANK.get(str(ddict.get("v2_phase") or "pending"), 0),
                    _STATUS_RANK.get(str(ddict.get("status") or "pending"), 0),
                    str(ddict.get("updated_at") or ""),
                )
                if s_key > d_key and non_pk_cols:
                    dst_conn.execute(
                        f"UPDATE page_tasks SET {update_assign} WHERE task_id = ?",
                        tuple(sdict[c] for c in non_pk_cols) + (tid,),
                    )

        if "api_usage" in src_tables and "api_usage" in dst_tables:
            usage_cols = (
                "task_id",
                "call_type",
                "model",
                "prompt_tokens",
                "output_tokens",
                "total_tokens",
                "created_at",
            )
            dst_usage_set = {
                tuple(r[c] for c in usage_cols)
                for r in dst_conn.execute(f"SELECT {', '.join(usage_cols)} FROM api_usage").fetchall()
            }
            for ur in src_conn.execute(f"SELECT {', '.join(usage_cols)} FROM api_usage").fetchall():
                tup = tuple(ur[c] for c in usage_cols)
                if tup not in dst_usage_set:
                    dst_conn.execute(
                        f"INSERT INTO api_usage ({', '.join(usage_cols)}) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        tup,
                    )
                    dst_usage_set.add(tup)

        if "articles_fts" in src_tables:
            if "articles_fts" not in dst_tables:
                create_row = src_conn.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name='articles_fts'"
                ).fetchone()
                if create_row and create_row["sql"]:
                    dst_conn.execute(str(create_row["sql"]))
                    dst_tables.add("articles_fts")
            if "articles_fts" in dst_tables:
                src_fts_cols = {
                    r["name"] for r in src_conn.execute("PRAGMA table_info(articles_fts)").fetchall()
                }
                dst_fts_cols = {
                    r["name"] for r in dst_conn.execute("PRAGMA table_info(articles_fts)").fetchall()
                }
                desired_fts_cols = [
                    "article_id",
                    "issue_date",
                    "issue_number",
                    "page_num",
                    "masthead",
                    "category",
                    "headline",
                    "subtitle",
                    "byline",
                    "body_text",
                    "search_text",
                    "output_dir",
                ]
                fts_cols = [c for c in desired_fts_cols if c in src_fts_cols and c in dst_fts_cols]
                if "article_id" in fts_cols and "output_dir" in fts_cols:
                    dst_fts_keys = {
                        (str(r["article_id"]), str(r["output_dir"]))
                        for r in dst_conn.execute("SELECT article_id, output_dir FROM articles_fts").fetchall()
                    }
                    for fr in src_conn.execute(f"SELECT {', '.join(fts_cols)} FROM articles_fts").fetchall():
                        key = (str(fr["article_id"]), str(fr["output_dir"]))
                        if key not in dst_fts_keys:
                            dst_conn.execute(
                                f"INSERT INTO articles_fts ({', '.join(fts_cols)}) VALUES ({', '.join('?' for _ in fts_cols)})",
                                tuple(fr[c] for c in fts_cols),
                            )
                            dst_fts_keys.add(key)

        dst_conn.commit()
    finally:
        if dst_conn is not None:
            try:
                dst_conn.close()
            except Exception:
                pass
        try:
            src_conn.close()
        except Exception:
            pass
    if should_backup:
        _safe_sqlite_backup(src_path, dst_db)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _join_target_path(target_root: str, rel_posix: str, target_is_posix: bool) -> str:
    rel = PurePosixPath(rel_posix.strip("/"))
    if target_is_posix:
        base = PurePosixPath(target_root.replace("\\", "/").rstrip("/") or "/")
        return (base / rel).as_posix()
    win_base = PureWindowsPath(target_root)
    return str(win_base / PureWindowsPath(*rel.parts))


def _rebase_path_value(
    raw_val: Optional[str],
    *,
    kind: Literal["input", "output", "staging"],
    target_root: str,
    target_is_posix: bool,
    known_src_roots: Tuple[str, ...] = (),
) -> Optional[str]:
    if not raw_val or not str(raw_val).strip():
        return raw_val
    norm = str(raw_val).strip().replace("\\", "/")
    norm_no_drive = norm[2:] if (len(norm) >= 2 and norm[1] == ":") else norm

    tail: Optional[str] = None
    for src_root in known_src_roots:
        sr = (src_root or "").strip().replace("\\", "/").rstrip("/")
        if not sr:
            continue
        if norm.lower() == sr.lower():
            return target_root.replace("\\", "/") if target_is_posix else str(PureWindowsPath(target_root))
        if norm.lower().startswith(f"{sr.lower()}/"):
            tail = norm[len(sr) + 1 :]
            break

    if tail is None:
        markers: Tuple[str, ...]
        if kind == "input":
            markers = ("/data/input/", "data/input/", "/input/", "input/")
        elif kind == "staging":
            markers = ("/.v2_staging/", ".v2_staging/")
        else:
            markers = ("/output_dataset/", "output_dataset/", "/output/", "output/")

        low = norm_no_drive.lower()
        for mk in markers:
            idx = low.rfind(mk)
            if idx != -1:
                if mk.startswith("/") or idx == 0:
                    tail = norm_no_drive[idx + len(mk) :]
                    break

    if tail is None:
        return raw_val
    tail = tail.lstrip("/")
    if not tail:
        return target_root.replace("\\", "/") if target_is_posix else str(PureWindowsPath(target_root))
    return _join_target_path(target_root, tail, target_is_posix)


def _rebase_sqlite_paths(
    db_path: Path,
    *,
    target_input_dir: str,
    target_output_dir: str,
    target_staging_dir: str,
    target_is_posix: bool,
    known_input_roots: Tuple[str, ...] = (),
    known_output_roots: Tuple[str, ...] = (),
    known_staging_roots: Tuple[str, ...] = (),
) -> None:
    """Rewrite stored file_path/output_dir/v2_staging_dir columns cleanly for cross-OS sync."""
    if not db_path.is_file():
        return
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        tables = {
            r["name"]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "page_tasks" in tables:
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(page_tasks)").fetchall()}
            has_staging = "v2_staging_dir" in cols
            sel_cols = "task_id, file_path, output_dir" + (", v2_staging_dir" if has_staging else "")
            rows = conn.execute(f"SELECT {sel_cols} FROM page_tasks").fetchall()
            for r in rows:
                new_fp = _rebase_path_value(
                    r["file_path"],
                    kind="input",
                    target_root=target_input_dir,
                    target_is_posix=target_is_posix,
                    known_src_roots=known_input_roots,
                )
                new_od = _rebase_path_value(
                    r["output_dir"],
                    kind="output",
                    target_root=target_output_dir,
                    target_is_posix=target_is_posix,
                    known_src_roots=known_output_roots,
                )
                if has_staging:
                    new_st = _rebase_path_value(
                        r["v2_staging_dir"],
                        kind="staging",
                        target_root=target_staging_dir,
                        target_is_posix=target_is_posix,
                        known_src_roots=known_staging_roots,
                    )
                    if (new_fp, new_od, new_st) != (r["file_path"], r["output_dir"], r["v2_staging_dir"]):
                        conn.execute(
                            "UPDATE page_tasks SET file_path = ?, output_dir = ?, v2_staging_dir = ? WHERE task_id = ?",
                            (new_fp, new_od, new_st, r["task_id"]),
                        )
                elif (new_fp, new_od) != (r["file_path"], r["output_dir"]):
                    conn.execute(
                        "UPDATE page_tasks SET file_path = ?, output_dir = ? WHERE task_id = ?",
                        (new_fp, new_od, r["task_id"]),
                    )

        if "articles_fts" in tables:
            fts_rows = conn.execute("SELECT rowid, output_dir FROM articles_fts").fetchall()
            for r in fts_rows:
                new_od = _rebase_path_value(
                    r["output_dir"],
                    kind="output",
                    target_root=target_output_dir,
                    target_is_posix=target_is_posix,
                    known_src_roots=known_output_roots,
                )
                if new_od != r["output_dir"]:
                    conn.execute(
                        "UPDATE articles_fts SET output_dir = ? WHERE rowid = ?",
                        (new_od, r["rowid"]),
                    )
        conn.commit()
    finally:
        conn.close()


class RemoteStorageSync:
    """Delta manifest calculator, safe archive packer/unpacker, and remote/mirror sync manager."""

    def __init__(
        self,
        local_input_dir: Path,
        local_output_dir: Path,
        local_db_path: Path,
        provider: Optional[CloudGPUProvider] = None,
        remote_host: Optional[str] = None,
        remote_port: int = 22,
        remote_user: str = "root",
        ssh_key_path: Optional[str] = None,
        remote_workspace_dir: str = "/workspace/gp-newspaper-ocr",
        local_mirror_dir: Optional[Path] = None,
    ) -> None:
        self.local_input_dir = Path(local_input_dir)
        self.local_output_dir = Path(local_output_dir)
        self.local_db_path = Path(local_db_path)
        self.provider = provider
        self.remote_host = (remote_host or (provider.ssh_host if provider else None) or "").strip() or None
        self.remote_port = int(remote_port if remote_host or not provider else provider.ssh_port)
        self.remote_user = (remote_user if remote_host or not provider else provider.ssh_user).strip()
        self.ssh_key_path = (
            (ssh_key_path or (provider.ssh_key_path if provider else None) or "").strip() or None
        )
        self.remote_workspace_dir = (
            provider.workspace_dir
            if provider is not None and remote_workspace_dir == "/workspace/gp-newspaper-ocr"
            else remote_workspace_dir
        )
        self.local_mirror_dir = Path(local_mirror_dir) if local_mirror_dir is not None else None

    def compute_manifest(
        self,
        root_dir: Path,
        exclude_prefixes: Tuple[str, ...] = (),
        exclude_names: Tuple[str, ...] = (),
    ) -> Dict[str, Dict[str, Any]]:
        """Walk `root_dir` and return `{rel_posix: {size, mtime, sha256}}`."""
        root = Path(root_dir)
        if not root.exists():
            return {}

        manifest: Dict[str, Dict[str, Any]] = {}
        norm_excludes = tuple(p.strip("/").replace("\\", "/") for p in exclude_prefixes if p)
        excluded_name_set = set(exclude_names)

        for dirpath, dirnames, filenames in os.walk(root):
            dir_obj = Path(dirpath)
            rel_dir_posix = dir_obj.relative_to(root).as_posix()
            if norm_excludes:
                kept_dirs: List[str] = []
                for d in sorted(dirnames):
                    sub_rel = d if rel_dir_posix == "." else f"{rel_dir_posix}/{d}"
                    if any(sub_rel == pref or sub_rel.startswith(f"{pref}/") for pref in norm_excludes):
                        continue
                    kept_dirs.append(d)
                dirnames[:] = kept_dirs
            else:
                dirnames.sort()

            for fname in sorted(filenames):
                if fname in excluded_name_set:
                    continue
                entry = dir_obj / fname
                if not entry.is_file():
                    continue
                rel_posix = entry.relative_to(root).as_posix()
                if any(rel_posix == pref or rel_posix.startswith(f"{pref}/") for pref in norm_excludes):
                    continue
                try:
                    stat = entry.stat()
                    manifest[rel_posix] = {
                        "size": int(stat.st_size),
                        "mtime": round(float(stat.st_mtime), 3),
                        "sha256": _sha256_file(entry),
                    }
                except OSError:
                    continue
        return dict(sorted(manifest.items()))

    def compute_delta(
        self,
        local_dir: Path,
        remote_manifest: Dict[str, Dict[str, Any]],
        exclude_prefixes: Tuple[str, ...] = (),
        exclude_names: Tuple[str, ...] = (),
    ) -> SyncDeltaPlan:
        """Compare `local_dir` against `remote_manifest` to determine new and modified files."""
        local_manifest = self.compute_manifest(
            local_dir,
            exclude_prefixes=exclude_prefixes,
            exclude_names=exclude_names,
        )
        new_files: List[str] = []
        modified_files: List[str] = []
        unchanged_count = 0
        total_bytes = 0

        for rel_path, local_meta in local_manifest.items():
            remote_meta = remote_manifest.get(rel_path)
            if remote_meta is None:
                new_files.append(rel_path)
                total_bytes += int(local_meta["size"])
                continue
            if (
                local_meta.get("sha256") != remote_meta.get("sha256")
                or int(local_meta.get("size", -1)) != int(remote_meta.get("size", -2))
            ):
                modified_files.append(rel_path)
                total_bytes += int(local_meta["size"])
            else:
                unchanged_count += 1

        return SyncDeltaPlan(
            new_files=new_files,
            modified_files=modified_files,
            unchanged_count=unchanged_count,
            total_bytes_to_transfer=total_bytes,
        )

    def _resolve_archive_output_path(self, out_archive: Path) -> Tuple[Path, bool]:
        """Choose `.tar.zst` when `zstandard` is available, otherwise `.tar.gz`."""
        name = out_archive.name
        zstd_ok = has_zstandard()

        if name.endswith(".tar.zst"):
            if zstd_ok:
                return out_archive, True
            return out_archive.with_name(name[: -len(".tar.zst")] + ".tar.gz"), False
        if name.endswith(".tar.gz") or name.endswith(".tgz"):
            return out_archive, False
        if name.endswith(".tar"):
            stem = name[: -len(".tar")]
            return (
                out_archive.with_name(f"{stem}.tar.zst") if zstd_ok else out_archive.with_name(f"{stem}.tar.gz"),
                zstd_ok,
            )
        suffix = ".tar.zst" if zstd_ok else ".tar.gz"
        return out_archive.with_name(f"{name}{suffix}"), zstd_ok

    def pack_delta_archive(
        self,
        base_dir: Path,
        rel_paths: List[str],
        out_archive: Path,
        extra_files: Optional[Dict[str, Path]] = None,
    ) -> Path:
        """
        Pack `rel_paths` under `base_dir` (and optional `extra_files`) into a `.tar.zst` or `.tar.gz`.

        SQLite files are snapshotted via `sqlite3.Connection.backup()` prior to archiving so live
        WAL-mode databases are never copied in an inconsistent state.
        """
        base = Path(base_dir)
        actual_out, use_zstd = self._resolve_archive_output_path(Path(out_archive))
        actual_out.parent.mkdir(parents=True, exist_ok=True)

        entries: List[Tuple[str, Path]] = []
        seen_arcnames = set()

        for rel in rel_paths:
            safe_rel = _validate_safe_relpath(rel)
            src = (base / safe_rel).resolve()
            if not src.is_relative_to(base.resolve()):
                raise ValueError(f"Source path escapes base_dir: {rel!r}")
            if not src.is_file():
                raise FileNotFoundError(f"Delta source file not found: {src}")
            if safe_rel not in seen_arcnames:
                entries.append((safe_rel, src))
                seen_arcnames.add(safe_rel)

        for arc_key, src_path in (extra_files or {}).items():
            safe_arc = _validate_safe_relpath(arc_key)
            src = Path(src_path)
            if not src.is_file():
                raise FileNotFoundError(f"Extra file not found: {src}")
            if safe_arc not in seen_arcnames:
                entries.append((safe_arc, src))
                seen_arcnames.add(safe_arc)

        with tempfile.TemporaryDirectory(prefix="gp_ocr_pack_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            prepared: List[Tuple[str, Path]] = []
            for idx, (arcname, src_path) in enumerate(entries):
                if _is_sqlite_candidate(src_path):
                    snap_path = tmp_dir / f"sqlite_snap_{idx}_{src_path.name}"
                    _safe_sqlite_backup(src_path, snap_path)
                    prepared.append((arcname, snap_path))
                else:
                    prepared.append((arcname, src_path))

            if use_zstd:
                import zstandard as zstd

                raw_tar = tmp_dir / "payload.tar"
                with tarfile.open(raw_tar, mode="w:") as tar:
                    for arcname, src_path in prepared:
                        tar.add(src_path, arcname=arcname, recursive=False)
                cctx = zstd.ZstdCompressor(level=3)
                with raw_tar.open("rb") as src_fh, actual_out.open("wb") as dst_fh:
                    cctx.copy_stream(src_fh, dst_fh)
            else:
                with tarfile.open(actual_out, mode="w:gz") as tar:
                    for arcname, src_path in prepared:
                        tar.add(src_path, arcname=arcname, recursive=False)

        return actual_out

    def unpack_delta_archive(self, archive_path: Path, dest_dir: Path) -> int:
        """Safely extract `.tar.zst`, `.tar.gz`, or `.tar` into `dest_dir`, blocking path traversal."""
        arc = Path(archive_path)
        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        dest_resolved = dest.resolve()

        def _extract_tar(tar_obj: tarfile.TarFile) -> int:
            extracted_count = 0
            members = tar_obj.getmembers()
            # Validate every member before writing anything to disk.
            validated: List[Tuple[tarfile.TarInfo, Path]] = []
            for member in members:
                if member.issym() or member.islnk():
                    raise ValueError(f"Symlink/hardlink members are forbidden in archive: {member.name!r}")
                if member.isdir():
                    stripped_dir = member.name.strip("/")
                    safe_dir = _validate_safe_relpath(stripped_dir) if stripped_dir not in ("", ".", "./.") else ""
                    if safe_dir:
                        target_dir = (dest_resolved / safe_dir).resolve()
                        if not target_dir.is_relative_to(dest_resolved):
                            raise ValueError(f"Directory path escapes destination: {member.name!r}")
                        validated.append((member, target_dir))
                    continue
                if not member.isreg():
                    continue
                safe_name = _validate_safe_relpath(member.name)
                target_file = (dest_resolved / safe_name).resolve()
                if not target_file.is_relative_to(dest_resolved):
                    raise ValueError(f"File path escapes destination: {member.name!r}")
                validated.append((member, target_file))

            for member, target_path in validated:
                if member.isdir():
                    target_path.mkdir(parents=True, exist_ok=True)
                    continue
                target_path.parent.mkdir(parents=True, exist_ok=True)
                extracted_stream = tar_obj.extractfile(member)
                if extracted_stream is None:
                    continue
                if target_path.suffix.lower() in _SQLITE_SUFFIXES:
                    for sidecar in (
                        Path(f"{target_path}-wal"),
                        Path(f"{target_path}-shm"),
                        Path(f"{target_path}-journal"),
                    ):
                        if sidecar.exists():
                            try:
                                sidecar.unlink()
                            except OSError:
                                pass
                tmp_target = target_path.with_name(f".{target_path.name}.tmp_extract")
                try:
                    with extracted_stream, tmp_target.open("wb") as out_fh:
                        shutil.copyfileobj(extracted_stream, out_fh)
                    os.replace(tmp_target, target_path)
                except BaseException:
                    tmp_target.unlink(missing_ok=True)
                    raise
                extracted_count += 1
            return extracted_count

        low_name = arc.name.lower()
        if low_name.endswith(".tar.zst") or low_name.endswith(".zst"):
            import zstandard as zstd

            dctx = zstd.ZstdDecompressor()
            with tempfile.TemporaryDirectory(prefix="gp_ocr_unpack_") as tmp_dir_str:
                raw_tar = Path(tmp_dir_str) / "unpacked.tar"
                with arc.open("rb") as src_fh, raw_tar.open("wb") as dst_fh:
                    dctx.copy_stream(src_fh, dst_fh)
                with tarfile.open(raw_tar, mode="r:") as tar:
                    return _extract_tar(tar)

        mode = "r:gz" if (low_name.endswith(".tar.gz") or low_name.endswith(".tgz")) else "r:"
        with tarfile.open(arc, mode=mode) as tar:
            return _extract_tar(tar)

    def _uses_colab_cli(self) -> bool:
        return bool(
            not self.remote_host
            and self.provider is not None
            and getattr(self.provider, "provider_name", "") == "colab"
            and getattr(self.provider, "session_name", None)
        )

    def _build_ssh_cmd(self, remote_command: str) -> List[str]:
        if self._uses_colab_cli() and hasattr(self.provider, "build_colab_ssh_command"):
            return self.provider.build_colab_ssh_command(remote_command)  # type: ignore[union-attr]
        if self.provider is not None and self.provider.ssh_host:
            return self.provider.build_ssh_base_args() + [remote_command]
        if not self.remote_host:
            raise ValueError("remote_host (or Colab session_name) is required for remote storage sync.")
        cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            "ConnectTimeout=15",
            "-p",
            str(self.remote_port),
        ]
        if self.ssh_key_path:
            cmd.extend(["-i", self.ssh_key_path])
        cmd.extend([f"{self.remote_user}@{self.remote_host}", remote_command])
        return cmd

    def _build_scp_cmd(self, src: str, dst: str) -> List[str]:
        cmd = [
            "scp",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-P",
            str(self.remote_port),
        ]
        if self.ssh_key_path:
            cmd.extend(["-i", self.ssh_key_path])
        cmd.extend([src, dst])
        return cmd

    def _build_upload_cmd(self, local_path: str, remote_path: str) -> List[str]:
        if self._uses_colab_cli() and hasattr(self.provider, "build_colab_upload_command"):
            return self.provider.build_colab_upload_command(local_path, remote_path)  # type: ignore[union-attr]
        scp_target = f"{self.remote_user}@{self.remote_host}:{remote_path}"
        return self._build_scp_cmd(local_path, scp_target)

    def _build_download_cmd(self, remote_path: str, local_path: str) -> List[str]:
        if self._uses_colab_cli() and hasattr(self.provider, "build_colab_download_command"):
            return self.provider.build_colab_download_command(remote_path, local_path)  # type: ignore[union-attr]
        scp_src = f"{self.remote_user}@{self.remote_host}:{remote_path}"
        return self._build_scp_cmd(scp_src, local_path)

    def _run_cmd(
        self,
        cmd: List[str],
        timeout_sec: float = 300.0,
        input_text: Optional[str] = None,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            cmd,
            input=input_text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
        )

    def _fetch_remote_manifest_ssh(
        self,
        remote_dir: str,
        exclude_prefixes: Tuple[str, ...] = (),
        exclude_names: Tuple[str, ...] = (),
    ) -> Dict[str, Dict[str, Any]]:
        norm_excl = [p.strip("/").replace("\\", "/") for p in exclude_prefixes if p]
        excl_names = list(exclude_names)
        py_snippet = (
            "import hashlib, json, os; from pathlib import Path; "
            f"root = Path({remote_dir!r}); "
            f"excl_p = {norm_excl!r}; excl_n = set({excl_names!r}); "
            "out = {}; "
            "def _h(p):\n"
            " h=hashlib.sha256()\n"
            " with p.open('rb') as f:\n"
            "  while True:\n"
            "   c=f.read(1048576)\n"
            "   if not c: break\n"
            "   h.update(c)\n"
            " return h.hexdigest()\n"
            "if root.exists():\n"
            " for dp, dns, fns in os.walk(root):\n"
            "  rel_d = Path(dp).relative_to(root).as_posix()\n"
            "  dns[:] = sorted(d for d in dns if not any((d if rel_d == '.' else f'{rel_d}/{d}') == pr or (d if rel_d == '.' else f'{rel_d}/{d}').startswith(pr + '/') for pr in excl_p))\n"
            "  for fn in sorted(fns):\n"
            "   if fn in excl_n: continue\n"
            "   p = Path(dp) / fn\n"
            "   if not p.is_file(): continue\n"
            "   rel = p.relative_to(root).as_posix()\n"
            "   if any(rel == pr or rel.startswith(pr + '/') for pr in excl_p): continue\n"
            "   st = p.stat()\n"
            "   out[rel] = {'size': st.st_size, 'mtime': round(st.st_mtime, 3), 'sha256': _h(p)}\n"
            "print(json.dumps(out))"
        )
        res = self._run_cmd(self._build_ssh_cmd(f"python3 -c {shlex.quote(py_snippet)}"), timeout_sec=300.0)
        if res.returncode != 0:
            raise RuntimeError(
                f"Remote manifest fetch failed over SSH (exit={res.returncode}): {res.stderr.strip()}"
            )
        try:
            data = json.loads(res.stdout or "{}")
            if not isinstance(data, dict):
                raise RuntimeError("Remote manifest probe did not return a JSON object.")
            return data
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid JSON returned from remote manifest probe: {exc}") from exc

    def push_to_remote(self, dry_run: bool = False) -> SyncExecutionResult:
        """Push new/modified input files and a consistent `run_state.sqlite` backup to mirror or remote SSH."""
        t0 = time.monotonic()
        warnings: List[str] = []
        db_exists = self.local_db_path.is_file()

        if not self.local_input_dir.exists():
            warnings.append(f"Local input directory does not exist: {self.local_input_dir}")

        if self.local_mirror_dir is not None:
            mirror_input = self.local_mirror_dir / "data" / "input"
            mirror_output = self.local_mirror_dir / "output_dataset"
            mirror_db = mirror_output / self.local_db_path.name

            remote_manifest = self.compute_manifest(mirror_input)
            delta = self.compute_delta(self.local_input_dir, remote_manifest)
            changed_files = delta.new_files + delta.modified_files
            db_bytes = self.local_db_path.stat().st_size if db_exists else 0
            planned_files = len(changed_files) + (1 if db_exists else 0)
            planned_bytes = delta.total_bytes_to_transfer + db_bytes

            if dry_run:
                return SyncExecutionResult(
                    direction="push",
                    files_transferred=planned_files,
                    bytes_transferred=planned_bytes,
                    archive_path=None,
                    db_synced=db_exists,
                    duration_sec=round(time.monotonic() - t0, 4),
                    warnings=warnings,
                )

            mirror_input.mkdir(parents=True, exist_ok=True)
            mirror_output.mkdir(parents=True, exist_ok=True)

            archive_str: Optional[str] = None
            db_synced = False
            if changed_files or db_exists:
                archive_dir = self.local_mirror_dir / ".sync_archives"
                archive_dir.mkdir(parents=True, exist_ok=True)
                ext = ".tar.zst" if has_zstandard() else ".tar.gz"
                archive_target = archive_dir / f"push_delta_{int(time.time() * 1000)}{ext}"
                with tempfile.TemporaryDirectory(prefix="gp_ocr_mirror_db_") as tmp_db_dir:
                    extra = None
                    if db_exists:
                        rebased_db = Path(tmp_db_dir) / self.local_db_path.name
                        _safe_sqlite_backup(self.local_db_path, rebased_db)
                        _rebase_sqlite_paths(
                            rebased_db,
                            target_input_dir=str(mirror_input.resolve()),
                            target_output_dir=str(mirror_output.resolve()),
                            target_staging_dir=str((mirror_output / ".v2_staging").resolve()),
                            target_is_posix=(os.name != "nt"),
                            known_input_roots=(str(self.local_input_dir), str(self.local_input_dir.resolve())),
                            known_output_roots=(str(self.local_output_dir), str(self.local_output_dir.resolve())),
                            known_staging_roots=(str(self.local_output_dir / ".v2_staging"), str((self.local_output_dir / ".v2_staging").resolve())),
                        )
                        extra = {f"__sync_db__/{self.local_db_path.name}": rebased_db}
                    packed = self.pack_delta_archive(
                        self.local_input_dir,
                        changed_files,
                        archive_target,
                        extra_files=extra,
                    )
                archive_str = str(packed)
                self.unpack_delta_archive(packed, mirror_input)

                staged_db = mirror_input / "__sync_db__" / self.local_db_path.name
                try:
                    if staged_db.is_file():
                        _merge_sqlite_db_into_target(staged_db, mirror_db)
                        db_synced = True
                finally:
                    shutil.rmtree(mirror_input / "__sync_db__", ignore_errors=True)

            return SyncExecutionResult(
                direction="push",
                files_transferred=planned_files,
                bytes_transferred=planned_bytes,
                archive_path=archive_str,
                db_synced=db_synced,
                duration_sec=round(time.monotonic() - t0, 4),
                warnings=warnings,
            )

        if not self.remote_host and not self._uses_colab_cli():
            raise ValueError("RemoteStorageSync requires `local_mirror_dir`, `remote_host`, or Colab `session_name`.")

        ws = self.remote_workspace_dir.rstrip("/")
        remote_input = f"{ws}/data/input"
        remote_output = f"{ws}/output_dataset"
        remote_manifest = self._fetch_remote_manifest_ssh(remote_input)
        delta = self.compute_delta(self.local_input_dir, remote_manifest)
        changed_files = delta.new_files + delta.modified_files
        db_bytes = self.local_db_path.stat().st_size if db_exists else 0
        planned_files = len(changed_files) + (1 if db_exists else 0)
        planned_bytes = delta.total_bytes_to_transfer + db_bytes

        if dry_run:
            return SyncExecutionResult(
                direction="push",
                files_transferred=planned_files,
                bytes_transferred=planned_bytes,
                archive_path=None,
                db_synced=db_exists,
                duration_sec=round(time.monotonic() - t0, 4),
                warnings=warnings,
            )

        if not changed_files and not db_exists:
            return SyncExecutionResult(
                direction="push",
                files_transferred=0,
                bytes_transferred=0,
                archive_path=None,
                db_synced=False,
                duration_sec=round(time.monotonic() - t0, 4),
                warnings=warnings,
            )

        with tempfile.TemporaryDirectory(prefix="gp_ocr_push_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            ext = ".tar.zst" if has_zstandard() else ".tar.gz"
            extra = None
            if db_exists:
                rebased_db = tmp_dir / self.local_db_path.name
                _safe_sqlite_backup(self.local_db_path, rebased_db)
                _rebase_sqlite_paths(
                    rebased_db,
                    target_input_dir=remote_input,
                    target_output_dir=remote_output,
                    target_staging_dir=f"{remote_output}/.v2_staging",
                    target_is_posix=True,
                    known_input_roots=(str(self.local_input_dir), str(self.local_input_dir.resolve())),
                    known_output_roots=(str(self.local_output_dir), str(self.local_output_dir.resolve())),
                    known_staging_roots=(str(self.local_output_dir / ".v2_staging"), str((self.local_output_dir / ".v2_staging").resolve())),
                )
                extra = {f"__sync_db__/{self.local_db_path.name}": rebased_db}
            packed = self.pack_delta_archive(
                self.local_input_dir,
                changed_files,
                tmp_dir / f"push_delta{ext}",
                extra_files=extra,
            )
            remote_tmp_arc = f"{ws}/.sync_tmp/{packed.name}"
            prep_cmd = f"mkdir -p {shlex.quote(remote_input)} {shlex.quote(remote_output)} {shlex.quote(ws + '/.sync_tmp')}"
            prep_res = self._run_cmd(self._build_ssh_cmd(prep_cmd), timeout_sec=30.0)
            if prep_res.returncode != 0:
                raise RuntimeError(f"Failed to prepare remote workspace dirs: {prep_res.stderr.strip()}")

            scp_res = self._run_cmd(self._build_upload_cmd(str(packed), remote_tmp_arc), timeout_sec=600.0)
            if scp_res.returncode != 0:
                raise RuntimeError(f"Failed to upload delta archive: {scp_res.stderr.strip()}")

            if packed.name.endswith(".zst"):
                py_zst_script = (
                    "import pathlib, tarfile, zstandard; "
                    f"arc=pathlib.Path({remote_tmp_arc!r}); out=pathlib.Path({remote_input!r}); raw=arc.with_suffix('.tar');\n"
                    "try:\n"
                    " with arc.open('rb') as sf, raw.open('wb') as df:\n"
                    "  zstandard.ZstdDecompressor().copy_stream(sf, df)\n"
                    " with tarfile.open(raw, 'r:') as tf:\n"
                    "  tf.extractall(out)\n"
                    "finally:\n"
                    " raw.unlink(missing_ok=True)\n"
                )
                extract_cmd = (
                    f"(command -v zstd >/dev/null 2>&1 && tar --zstd -xf {shlex.quote(remote_tmp_arc)} -C {shlex.quote(remote_input)} "
                    f"|| python3 -c {shlex.quote(py_zst_script)})"
                )
            else:
                extract_cmd = f"tar -xzf {shlex.quote(remote_tmp_arc)} -C {shlex.quote(remote_input)}"

            db_name = self.local_db_path.name
            remote_staged_db = f"{remote_input}/__sync_db__/{db_name}"
            remote_final_db = f"{remote_output}/{db_name}"
            py_remote_merge = (
                "import shutil, sqlite3; from pathlib import Path; "
                f"src_p = Path({remote_staged_db!r}); dst_p = Path({remote_final_db!r}); "
                "PR={'pending':0,'stage1a_done':1,'stage1b_done':2,'stage2a_done':3,'stage2b_done':4,'completed':5}; "
                "SR={'pending':0,'processing':1,'failed':2,'needs_review':3,'completed':4}; "
                "\n"
                "def _rm_sc(p):\n"
                " for s in (Path(str(p)+'-wal'),Path(str(p)+'-shm'),Path(str(p)+'-journal')):\n"
                "  s.unlink(missing_ok=True)\n"
                "if src_p.is_file():\n"
                " if not dst_p.is_file() or dst_p.stat().st_size == 0:\n"
                "  dst_p.parent.mkdir(parents=True, exist_ok=True)\n"
                "  _rm_sc(dst_p); shutil.move(str(src_p), str(dst_p))\n"
                " else:\n"
                "  sc=sqlite3.connect(str(src_p), timeout=30.0); sc.row_factory=sqlite3.Row\n"
                "  dc=sqlite3.connect(str(dst_p), timeout=30.0); dc.row_factory=sqlite3.Row\n"
                "  move_over=False\n"
                "  try:\n"
                "   st={r['name'] for r in sc.execute(\"SELECT name FROM sqlite_master WHERE type='table'\")}\n"
                "   dt={r['name'] for r in dc.execute(\"SELECT name FROM sqlite_master WHERE type='table'\")}\n"
                "   if 'page_tasks' in st and 'page_tasks' not in dt:\n"
                "    move_over=True\n"
                "   elif 'page_tasks' in st and 'page_tasks' in dt:\n"
                "    scols=[r['name'] for r in sc.execute('PRAGMA table_info(page_tasks)')]\n"
                "    dset={r['name'] for r in dc.execute('PRAGMA table_info(page_tasks)')}\n"
                "    cc=[c for c in scols if c in dset]\n"
                "    npk=[c for c in cc if c!='task_id']\n"
                "    if 'task_id' in cc:\n"
                "     dr={str(r['task_id']):dict(r) for r in dc.execute('SELECT '+', '.join(cc)+' FROM page_tasks')}\n"
                "     for sr in sc.execute('SELECT '+', '.join(cc)+' FROM page_tasks'):\n"
                "      sd=dict(sr); tid=str(sd['task_id']); dd=dr.get(tid)\n"
                "      if dd is None:\n"
                "       dc.execute('INSERT INTO page_tasks ('+', '.join(cc)+') VALUES ('+', '.join('?' for _ in cc)+')', tuple(sd[c] for c in cc))\n"
                "      else:\n"
                "       sk=(PR.get(str(sd.get('v2_phase') or 'pending'),0),SR.get(str(sd.get('status') or 'pending'),0),str(sd.get('updated_at') or ''))\n"
                "       dk=(PR.get(str(dd.get('v2_phase') or 'pending'),0),SR.get(str(dd.get('status') or 'pending'),0),str(dd.get('updated_at') or ''))\n"
                "       if sk>dk and npk:\n"
                "        dc.execute('UPDATE page_tasks SET '+', '.join(f'{c}=?' for c in npk)+' WHERE task_id=?', tuple(sd[c] for c in npk)+(tid,))\n"
                "    if 'api_usage' in st and 'api_usage' in dt:\n"
                "     uc=('task_id','call_type','model','prompt_tokens','output_tokens','total_tokens','created_at')\n"
                "     du={tuple(r[c] for c in uc) for r in dc.execute('SELECT '+', '.join(uc)+' FROM api_usage')}\n"
                "     for ur in sc.execute('SELECT '+', '.join(uc)+' FROM api_usage'):\n"
                "      t=tuple(ur[c] for c in uc)\n"
                "      if t not in du: dc.execute('INSERT INTO api_usage ('+', '.join(uc)+') VALUES (?,?,?,?,?,?,?)', t); du.add(t)\n"
                "    dc.commit()\n"
                "  finally:\n"
                "   dc.close(); sc.close()\n"
                "  if move_over:\n"
                "   _rm_sc(dst_p); shutil.move(str(src_p), str(dst_p))\n"
                "  else:\n"
                "   src_p.unlink(missing_ok=True)\n"
            )
            unpack_cmd = (
                f"{extract_cmd} && "
                f"if [ -f {shlex.quote(remote_staged_db)} ]; then "
                f"python3 -c {shlex.quote(py_remote_merge)} && "
                f"rm -rf {shlex.quote(remote_input + '/__sync_db__')}; fi && "
                f"rm -f {shlex.quote(remote_tmp_arc)}"
            )
            unpack_res = self._run_cmd(self._build_ssh_cmd(unpack_cmd), timeout_sec=120.0)
            if unpack_res.returncode != 0:
                raise RuntimeError(f"Failed to unpack delta archive on remote: {unpack_res.stderr.strip()}")

        return SyncExecutionResult(
            direction="push",
            files_transferred=planned_files,
            bytes_transferred=planned_bytes,
            archive_path=None,
            db_synced=db_exists,
            duration_sec=round(time.monotonic() - t0, 4),
            warnings=warnings,
        )

    def pull_from_remote(self, dry_run: bool = False) -> SyncExecutionResult:
        """Pull `output_dataset/` artifacts and `run_state.sqlite` safely back to the local workspace."""
        t0 = time.monotonic()
        warnings: List[str] = []

        if self.local_mirror_dir is not None:
            mirror_output = self.local_mirror_dir / "output_dataset"
            mirror_db = mirror_output / self.local_db_path.name
            db_name = self.local_db_path.name
            excluded_names = (
                db_name,
                f"{db_name}-wal",
                f"{db_name}-shm",
                f"{db_name}-journal",
            )
            excluded_prefixes = (".v2_staging", ".sync_archives")

            if not mirror_output.exists():
                warnings.append(f"Mirror output directory does not exist: {mirror_output}")
                return SyncExecutionResult(
                    direction="pull",
                    files_transferred=0,
                    bytes_transferred=0,
                    archive_path=None,
                    db_synced=False,
                    duration_sec=round(time.monotonic() - t0, 4),
                    warnings=warnings,
                )

            local_manifest = self.compute_manifest(
                self.local_output_dir,
                exclude_prefixes=excluded_prefixes,
                exclude_names=excluded_names,
            )
            delta = self.compute_delta(
                mirror_output,
                local_manifest,
                exclude_prefixes=excluded_prefixes,
                exclude_names=excluded_names,
            )
            changed_files = delta.new_files + delta.modified_files
            db_exists = mirror_db.is_file()
            db_bytes = mirror_db.stat().st_size if db_exists else 0
            planned_files = len(changed_files) + (1 if db_exists else 0)
            planned_bytes = delta.total_bytes_to_transfer + db_bytes

            if dry_run:
                return SyncExecutionResult(
                    direction="pull",
                    files_transferred=planned_files,
                    bytes_transferred=planned_bytes,
                    archive_path=None,
                    db_synced=db_exists,
                    duration_sec=round(time.monotonic() - t0, 4),
                    warnings=warnings,
                )

            self.local_output_dir.mkdir(parents=True, exist_ok=True)
            archive_str: Optional[str] = None
            db_synced = False
            if changed_files or db_exists:
                archive_dir = self.local_mirror_dir / ".sync_archives"
                archive_dir.mkdir(parents=True, exist_ok=True)
                ext = ".tar.zst" if has_zstandard() else ".tar.gz"
                archive_target = archive_dir / f"pull_delta_{int(time.time() * 1000)}{ext}"
                extra = {f"__sync_db__/{db_name}": mirror_db} if db_exists else None
                packed = self.pack_delta_archive(
                    mirror_output,
                    changed_files,
                    archive_target,
                    extra_files=extra,
                )
                archive_str = str(packed)
                self.unpack_delta_archive(packed, self.local_output_dir)

                staged_db = self.local_output_dir / "__sync_db__" / db_name
                try:
                    if staged_db.is_file():
                        _rebase_sqlite_paths(
                            staged_db,
                            target_input_dir=str(self.local_input_dir.resolve()),
                            target_output_dir=str(self.local_output_dir.resolve()),
                            target_staging_dir=str((self.local_output_dir / ".v2_staging").resolve()),
                            target_is_posix=(os.name != "nt"),
                            known_input_roots=(str(self.local_mirror_dir / "data" / "input"), str((self.local_mirror_dir / "data" / "input").resolve())),
                            known_output_roots=(str(mirror_output), str(mirror_output.resolve())),
                            known_staging_roots=(str(mirror_output / ".v2_staging"), str((mirror_output / ".v2_staging").resolve())),
                        )
                        _merge_sqlite_db_into_target(staged_db, self.local_db_path)
                        db_synced = True
                finally:
                    shutil.rmtree(self.local_output_dir / "__sync_db__", ignore_errors=True)

            return SyncExecutionResult(
                direction="pull",
                files_transferred=planned_files,
                bytes_transferred=planned_bytes,
                archive_path=archive_str,
                db_synced=db_synced,
                duration_sec=round(time.monotonic() - t0, 4),
                warnings=warnings,
            )

        if not self.remote_host and not self._uses_colab_cli():
            raise ValueError("RemoteStorageSync requires `local_mirror_dir`, `remote_host`, or Colab `session_name`.")

        ws = self.remote_workspace_dir.rstrip("/")
        remote_input = f"{ws}/data/input"
        remote_output = f"{ws}/output_dataset"
        db_name = self.local_db_path.name
        excluded_prefixes = (".v2_staging", ".sync_archives")
        excluded_sidecars = (
            f"{db_name}-wal",
            f"{db_name}-shm",
            f"{db_name}-journal",
        )
        remote_manifest = self._fetch_remote_manifest_ssh(
            remote_output,
            exclude_prefixes=excluded_prefixes,
            exclude_names=excluded_sidecars,
        )
        db_exists_remote = db_name in remote_manifest
        remote_db_bytes = int((remote_manifest.get(db_name) or {}).get("size", 0))
        remote_output_manifest = {
            k: v for k, v in remote_manifest.items() if k != db_name
        }

        local_manifest = self.compute_manifest(
            self.local_output_dir,
            exclude_prefixes=excluded_prefixes,
            exclude_names=(db_name, *excluded_sidecars),
        )
        changed_remote_files: List[str] = []
        changed_bytes = 0
        for rel_p, r_meta in remote_output_manifest.items():
            l_meta = local_manifest.get(rel_p)
            if (
                l_meta is None
                or l_meta.get("sha256") != r_meta.get("sha256")
                or int(l_meta.get("size", -1)) != int(r_meta.get("size", -2))
            ):
                changed_remote_files.append(rel_p)
                changed_bytes += int(r_meta.get("size", 0))

        planned_files = len(changed_remote_files) + (1 if db_exists_remote else 0)
        planned_bytes = changed_bytes + remote_db_bytes

        if dry_run:
            return SyncExecutionResult(
                direction="pull",
                files_transferred=planned_files,
                bytes_transferred=planned_bytes,
                archive_path=None,
                db_synced=db_exists_remote,
                duration_sec=round(time.monotonic() - t0, 4),
                warnings=warnings,
            )

        if not changed_remote_files and not db_exists_remote:
            return SyncExecutionResult(
                direction="pull",
                files_transferred=0,
                bytes_transferred=0,
                archive_path=None,
                db_synced=False,
                duration_sec=round(time.monotonic() - t0, 4),
                warnings=warnings,
            )

        remote_arc = f"{ws}/.sync_tmp/pull_output.tar.gz"
        remote_db = f"{remote_output}/{db_name}"
        py_pack = (
            "import json, shutil, sqlite3, sys, tarfile, tempfile; from pathlib import Path; "
            f"out_dir = Path({remote_output!r}); arc = Path({remote_arc!r}); db_p = Path({remote_db!r}); "
            "rel_files = json.loads(sys.stdin.read() or '[]'); "
            "arc.parent.mkdir(parents=True, exist_ok=True); "
            "tmp = Path(tempfile.mkdtemp()); "
            "snap = tmp / db_p.name;\n"
            "try:\n"
            " if db_p.is_file():\n"
            "  sc = sqlite3.connect(str(db_p), timeout=30.0)\n"
            "  try:\n"
            "   dc = sqlite3.connect(str(snap), timeout=30.0)\n"
            "   try: sc.backup(dc)\n"
            "   finally: dc.close()\n"
            "  finally: sc.close()\n"
            " with tarfile.open(arc, 'w:gz') as tar:\n"
            "  for rp in rel_files:\n"
            "   fp = out_dir / rp\n"
            "   if fp.is_file(): tar.add(fp, arcname=rp, recursive=False)\n"
            "  if snap.is_file(): tar.add(snap, arcname='__sync_db__/' + db_p.name)\n"
            "finally:\n"
            " shutil.rmtree(tmp, ignore_errors=True)\n"
        )
        pack_res = self._run_cmd(
            self._build_ssh_cmd(f"python3 -c {shlex.quote(py_pack)}"),
            timeout_sec=300.0,
            input_text=json.dumps(changed_remote_files),
        )
        if pack_res.returncode != 0:
            raise RuntimeError(f"Failed to pack remote output on SSH host: {pack_res.stderr.strip()}")

        with tempfile.TemporaryDirectory(prefix="gp_ocr_pull_") as tmp_dir_str:
            local_arc = Path(tmp_dir_str) / "pull_output.tar.gz"
            scp_res = self._run_cmd(self._build_download_cmd(remote_arc, str(local_arc)), timeout_sec=600.0)
            if scp_res.returncode != 0:
                raise RuntimeError(f"Failed to download output archive: {scp_res.stderr.strip()}")
            try:
                self._run_cmd(self._build_ssh_cmd(f"rm -f {shlex.quote(remote_arc)}"), timeout_sec=20.0)
            except Exception:
                pass

            extracted = self.unpack_delta_archive(local_arc, self.local_output_dir)
            staged_db = self.local_output_dir / "__sync_db__" / db_name
            db_synced = False
            try:
                if staged_db.is_file():
                    _rebase_sqlite_paths(
                        staged_db,
                        target_input_dir=str(self.local_input_dir.resolve()),
                        target_output_dir=str(self.local_output_dir.resolve()),
                        target_staging_dir=str((self.local_output_dir / ".v2_staging").resolve()),
                        target_is_posix=(os.name != "nt"),
                        known_input_roots=(remote_input,),
                        known_output_roots=(remote_output,),
                        known_staging_roots=(f"{remote_output}/.v2_staging",),
                    )
                    _merge_sqlite_db_into_target(staged_db, self.local_db_path)
                    db_synced = True
            finally:
                shutil.rmtree(self.local_output_dir / "__sync_db__", ignore_errors=True)

            return SyncExecutionResult(
                direction="pull",
                files_transferred=extracted,
                bytes_transferred=int(local_arc.stat().st_size),
                archive_path=None,
                db_synced=db_synced,
                duration_sec=round(time.monotonic() - t0, 4),
                warnings=warnings,
            )

    def cleanup_completed_staging(
        self,
        staging_dir: Path,
        completed_task_ids: List[str],
        remove_intermediate_artifacts: bool = False,
    ) -> Dict[str, int]:
        """
        Remove heavy intermediate `crops/` directories for completed pages while preserving
        `stage1b_layout.json`, `stage2b_page_result.json`, and other metadata JSONs.

        When `remove_intermediate_artifacts=True`, also delete large intermediate artifacts
        (`som_overlay.jpg`, `deskewed_*.jpg`, `stage1a.json`, `stage1b_layout.json`,
        `stage2a_draft.json`, `preprocess_meta.json`) for completed pages.
        """
        root = Path(staging_dir)
        stats = {
            "pages_cleaned": 0,
            "dirs_removed": 0,
            "files_removed": 0,
            "bytes_freed": 0,
        }
        if not root.exists():
            return stats

        intermediate_names = (
            "som_overlay.jpg",
            "deskewed_vlm.jpg",
            "deskewed_archive.jpg",
            "stage1a.json",
            "stage1b_layout.json",
            "stage2a_draft.json",
            "preprocess_meta.json",
        )

        root_resolved = root.resolve()
        cleaned_crops_dirs: set[Path] = set()
        processed_page_dirs: set[Path] = set()

        for task_id in completed_task_ids:
            safe_tid = (task_id or "").strip()
            if not safe_tid or ".." in safe_tid or "/" in safe_tid or "\\" in safe_tid:
                continue

            sanitized = sanitize_filename(safe_tid, max_len=70)
            candidates = [safe_tid]
            if len(safe_tid) > 70 or sanitized != safe_tid:
                digest = hashlib.sha1(safe_tid.encode("utf-8")).hexdigest()[:8]
                candidates.append(f"{sanitized}_{digest}")
            if sanitized not in candidates:
                candidates.append(sanitized)

            page_dir: Optional[Path] = None
            for cand in candidates:
                cand_page_dir = (root_resolved / cand).resolve()
                if not cand_page_dir.is_relative_to(root_resolved):
                    continue
                if cand_page_dir.is_dir():
                    page_dir = cand_page_dir
                    break

            if page_dir is None or page_dir in processed_page_dirs:
                continue
            processed_page_dirs.add(page_dir)

            cleaned_this_page = False
            crops_dir = page_dir / "crops"
            if crops_dir.is_dir() and crops_dir not in cleaned_crops_dirs:
                cleaned_crops_dirs.add(crops_dir)

                file_count = 0
                byte_count = 0
                for item in crops_dir.rglob("*"):
                    if item.is_file():
                        file_count += 1
                        try:
                            byte_count += int(item.stat().st_size)
                        except OSError:
                            pass

                shutil.rmtree(crops_dir)
                stats["dirs_removed"] += 1
                stats["files_removed"] += file_count
                stats["bytes_freed"] += byte_count
                cleaned_this_page = True

            if remove_intermediate_artifacts:
                for name in intermediate_names:
                    target = page_dir / name
                    if not target.is_file():
                        continue
                    try:
                        byte_count = int(target.stat().st_size)
                    except OSError:
                        byte_count = 0
                    try:
                        target.unlink()
                    except OSError:
                        continue
                    stats["files_removed"] += 1
                    stats["bytes_freed"] += byte_count
                    cleaned_this_page = True

            if cleaned_this_page:
                stats["pages_cleaned"] += 1

        return stats
