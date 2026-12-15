"""Security: safe upload handling.

Extracts zip/tar archives with per-member containment checks: every member
must resolve inside the destination directory, symlink/hardlink members are
rejected, and member count / total size are capped (zip-bomb guard).
"""

import tarfile
import zipfile
from pathlib import Path

MAX_MEMBERS = 1000
MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB


def _resolve_member(dest_dir: Path, member_name: str) -> Path:
    if not member_name or Path(member_name).is_absolute():
        raise ValueError(f"Path traversal detected in archive entry: {member_name}")
    # Reject Windows drive/UNC forms that POSIX Path would treat as relative.
    if ":" in member_name.split("/")[0] or member_name.startswith("\\\\"):
        raise ValueError(f"Path traversal detected in archive entry: {member_name}")
    resolved = (dest_dir / member_name).resolve()
    if not resolved.is_relative_to(dest_dir):
        raise ValueError(f"Path traversal detected in archive entry: {member_name}")
    return resolved


def sanitize_archive_member(member_name: str) -> str:
    if member_name.startswith("/") or ".." in Path(member_name).parts:
        raise ValueError(f"Path traversal detected in archive entry: {member_name}")
    return member_name


def extract_archive_safe(source_path: str, dest_dir: str) -> list[str]:
    dest = Path(dest_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    total = 0

    if zipfile.is_zipfile(source_path):
        with zipfile.ZipFile(source_path, "r") as zf:
            members = zf.namelist()
            if len(members) > MAX_MEMBERS:
                raise ValueError("Archive contains too many members")
            for member in members:
                target = _resolve_member(dest, member)
                info = zf.getinfo(member)
                # Unix symlink members carry S_IFLNK in external_attr.
                if (info.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError(f"Symlink archive entry rejected: {member}")
                total += info.file_size
                if total > MAX_TOTAL_BYTES:
                    raise ValueError("Archive extracted size exceeds limit")
                if member.endswith("/"):
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src, open(target, "wb") as out:
                    shutil_copy(src, out)
                extracted.append(str(target))
        return extracted

    if tarfile.is_tarfile(source_path):
        with tarfile.open(source_path, "r:*") as tf:
            members = tf.getmembers()  # type: ignore[assignment]
            if len(members) > MAX_MEMBERS:
                raise ValueError("Archive contains too many members")
            for member in members:
                if member.issym() or member.islnk():  # type: ignore[attr-defined]
                    raise ValueError(f"Link archive entry rejected: {member.name}")  # type: ignore[attr-defined]
                target = _resolve_member(dest, member.name)  # type: ignore[attr-defined]
                total += member.size  # type: ignore[attr-defined]
                if total > MAX_TOTAL_BYTES:
                    raise ValueError("Archive extracted size exceeds limit")
                if member.isdir():  # type: ignore[attr-defined]
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if not member.isfile():  # type: ignore[attr-defined]
                    raise ValueError(f"Unsupported archive entry type: {member.name}")  # type: ignore[attr-defined]
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)  # type: ignore[assignment]
                if src is None:
                    continue
                with open(target, "wb") as out:
                    shutil_copy(src, out)
                extracted.append(str(target))
    return extracted


def shutil_copy(src, out) -> None:  # tiny local copy helper (capped by caller totals)
    while True:
        chunk = src.read(1024 * 1024)
        if not chunk:
            break
        out.write(chunk)


__all__ = ["extract_archive_safe", "sanitize_archive_member"]
