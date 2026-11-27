"""Centralized configuration and environment helpers for clipping.in."""

import os
import shutil

APP_TITLE = "clipping.in — Automated Video Highlight & Dynamic Pay-Per-Publish API"
APP_VERSION = "2.0.0"

DATABASE_URL = os.environ.get("CLIPPING_DATABASE_URL", "sqlite:///./highlights.db")

UPLOAD_DIR = "uploads"
CLIPS_DIR = "clips"
INVOICES_DIR = "invoices"
STATIC_DIR = "static"
BACKUPS_DIR = "backups"

RATE_PER_CLIP_INR = float(os.environ.get("CLIPPING_RATE_INR", "15.0"))
WHISPER_MODEL_NAME = os.environ.get("CLIPPING_WHISPER_MODEL", "tiny")
ADMIN_ACCESS_KEY = os.environ.get("CLIPPING_ADMIN_KEY", "clipping-admin-2026")

HOOK_KEYWORDS = {
    "secret", "mistake", "important", "truth", "never", "always",
    "how", "why", "best", "worst", "money", "ai", "build", "crazy", "stop",
}


def ensure_runtime_dirs() -> None:
    """Create required storage directories if they do not exist."""
    for folder in (UPLOAD_DIR, CLIPS_DIR, INVOICES_DIR, STATIC_DIR, BACKUPS_DIR):
        os.makedirs(folder, exist_ok=True)


def ensure_ffmpeg_on_path() -> None:
    """Ensure local user-installed FFmpeg is visible even if the shell predates PATH updates."""
    if shutil.which("ffmpeg") is not None:
        return
    local_bin = os.path.join(
        os.environ.get("LOCALAPPDATA", ""),
        "ffmpeg",
        "ffmpeg-master-latest-win64-gpl",
        "bin",
    )
    if os.path.isdir(local_bin):
        os.environ["PATH"] = local_bin + os.pathsep + os.environ.get("PATH", "")
