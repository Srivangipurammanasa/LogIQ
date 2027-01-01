"""Input validation and optional privacy masking helpers."""

from __future__ import annotations

import re
from pathlib import Path

ALLOWED_EXTENSIONS = {".log", ".txt", ".csv", ".json", ".jsonl"}
_IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def validate_upload(filename: str, size_bytes: int, max_upload_mb: int = 250) -> tuple[bool, str]:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return False, f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}"
    max_bytes = max_upload_mb * 1024 * 1024
    if size_bytes <= 0:
        return False, "Uploaded file is empty."
    if size_bytes > max_bytes:
        return False, f"File exceeds max upload limit of {max_upload_mb} MB."
    return True, "OK"


def sanitize_filename(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name)
    return stem[:120] or "upload.log"


def mask_ips(text: str) -> str:
    if not text:
        return text
    return _IP_RE.sub("<IP_MASKED>", text)

