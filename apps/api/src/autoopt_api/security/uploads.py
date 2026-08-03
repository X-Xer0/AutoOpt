"""Security: safe upload handling"""

import os
import tarfile
import zipfile


def sanitize_archive_member(member_name: str) -> str:
    if member_name.startswith("/") or ".." in member_name:
        raise ValueError(f"Path traversal detected in archive entry: {member_name}")

    return member_name


def extract_archive_safe(source_path: str, dest_dir: str) -> list[str]:
    os.makedirs(dest_dir, exist_ok=True)
    extracted = []

    if zipfile.is_zipfile(source_path):
        with zipfile.ZipFile(source_path, "r") as zf:
            for member in zf.namelist():
                sanitize_archive_member(member)
                zf.extract(member, dest_dir)
                extracted.append(os.path.join(dest_dir, member))

    if tarfile.is_tarfile(source_path):
        with tarfile.open(source_path, "r:*") as tf:
            for member in tf.getmembers():
                sanitize_archive_member(member.name)
                tf.extract(member, dest_dir)
                extracted.append(os.path.join(dest_dir, member.name))

    return extracted
