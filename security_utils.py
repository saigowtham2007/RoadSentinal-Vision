"""Security hardening utilities for RoadSentinel Vision."""

from __future__ import annotations

import html
import os
from pathlib import Path
import tempfile
from typing import Any, BinaryIO
import uuid

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
MAX_UPLOAD_BYTES = int(os.getenv("ROADSENTINEL_MAX_UPLOAD_MB", "200")) * 1024 * 1024


def escape_html(value: Any) -> str:
    """Safely HTML-escape dynamic text before rendering inside HTML templates."""
    return html.escape("" if value is None else str(value), quote=True)


def safe_resolve_path(base_dir: str | Path, target_path: str | Path) -> Path:
    """Resolve ``target_path`` and verify it stays strictly within ``base_dir``.

    Raises:
        ValueError: If ``target_path`` escapes ``base_dir`` (path traversal) or is empty.
    """
    raw_str = str(target_path).strip()
    if not raw_str:
        raise ValueError("Empty path is not permitted.")

    base_root = Path(base_dir).resolve()
    raw_path = Path(raw_str)

    if raw_path.is_absolute():
        candidate = raw_path.resolve()
    else:
        cwd_candidate = raw_path.resolve()
        if cwd_candidate.is_relative_to(base_root):
            candidate = cwd_candidate
        else:
            candidate = (base_root / raw_path).resolve()

    if not candidate.is_relative_to(base_root):
        raise ValueError(
            f"Path traversal blocked: {target_path!r} escapes base directory {base_root}"
        )
    return candidate


def safe_resolve_evidence_path(
    target_path: str | Path,
    base_dir: str | Path | None = None,
) -> Path:
    """Resolve an evidence image path against ``base_dir`` or project/temp roots."""
    raw_str = str(target_path).strip()
    if not raw_str:
        raise ValueError("Empty evidence path.")

    if base_dir is not None:
        return safe_resolve_path(base_dir, raw_str)

    raw_path = Path(raw_str)
    if ".." in raw_path.parts:
        raise ValueError(f"Parent traversal segment '..' blocked in {target_path!r}")

    resolved = raw_path.resolve()
    allowed_roots = [Path.cwd().resolve(), Path(tempfile.gettempdir()).resolve()]
    if not any(resolved.is_relative_to(root) for root in allowed_roots):
        raise ValueError(f"Evidence path outside allowed directories: {target_path!r}")
    return resolved


def validate_video_bytes(
    filename: str,
    header_bytes: bytes,
    total_size: int,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> str:
    """Validate uploaded video extension, size cap, and container magic bytes.

    Returns:
        Normalized lowercase file extension (e.g. ``'.mp4'``).

    Raises:
        ValueError: If extension, size, or magic bytes are invalid.
    """
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension {ext!r}. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}"
        )

    if total_size <= 0 or total_size > max_bytes:
        raise ValueError(
            f"File size {total_size} bytes exceeds allowed range (1..{max_bytes} bytes)."
        )

    if len(header_bytes) < 12:
        raise ValueError("File header too short to verify video container signature.")

    if ext in {".mp4", ".mov"}:
        if header_bytes[4:8] != b"ftyp":
            raise ValueError(
                f"Invalid {ext} header: missing ISO 'ftyp' box signature."
            )
    elif ext == ".avi":
        if not (header_bytes[:4] == b"RIFF" and header_bytes[8:12] == b"AVI "):
            raise ValueError("Invalid .avi header: missing 'RIFF'/'AVI ' signature.")
    elif ext == ".mkv":
        if header_bytes[:4] != b"\x1a\x45\xdf\xa3":
            raise ValueError("Invalid .mkv header: missing EBML 0x1A45DFA3 signature.")

    return ext


def validate_and_save_video_upload(
    uploaded_file: Any,
    dest_dir: str | Path,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> Path:
    """Validate a Streamlit/file-like upload and store it with a server-side UUID name."""
    filename = getattr(uploaded_file, "name", "")
    data: bytes
    if hasattr(uploaded_file, "getbuffer"):
        buf = uploaded_file.getbuffer()
        total_size = len(buf)
        header = bytes(buf[:16])
        ext = validate_video_bytes(filename, header, total_size, max_bytes=max_bytes)
        data = bytes(buf)
    elif isinstance(uploaded_file, (bytes, bytearray)):
        data = bytes(uploaded_file)
        ext = validate_video_bytes(filename, data[:16], len(data), max_bytes=max_bytes)
    else:
        stream: BinaryIO = uploaded_file
        data = stream.read(max_bytes + 1)
        ext = validate_video_bytes(filename, data[:16], len(data), max_bytes=max_bytes)

    dest_root = Path(dest_dir)
    dest_root.mkdir(parents=True, exist_ok=True)
    server_filename = f"upload_{uuid.uuid4().hex[:12]}{ext}"
    out_path = safe_resolve_path(dest_root, server_filename)
    out_path.write_bytes(data)
    return out_path
