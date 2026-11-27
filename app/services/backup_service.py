"""Full-system backup archive builder for clipping.in (SQLite snapshot + ML reports)."""

from datetime import datetime
import json
import os
import sqlite3
import tempfile
import zipfile

from sqlalchemy.orm import Session

from app.config import BACKUPS_DIR
from app.models import ContactMessage, HighlightClip, Invoice, SocialShare, VideoJob


def _sqlite_path_from_db(db: Session) -> str | None:
    bind = db.get_bind()
    url = str(getattr(bind, "url", ""))
    if not url.startswith("sqlite:///"):
        return None
    raw_path = url.replace("sqlite:///", "", 1)
    if raw_path in ("", ":memory:") or not os.path.isfile(raw_path):
        return None
    return raw_path


def create_backup_snapshot(db: Session, output_dir: str = BACKUPS_DIR) -> dict:
    """Create a zip archive containing a consistent SQLite snapshot and ML artifacts."""
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    filename = f"clipping_backup_{ts}.zip"
    zip_path = os.path.join(output_dir, filename)

    manifest = {
        "brand": "clipping.in",
        "created_at": datetime.utcnow().isoformat() + "Z",
        "counts": {
            "video_jobs": db.query(VideoJob).count(),
            "highlight_clips": db.query(HighlightClip).count(),
            "invoices": db.query(Invoice).count(),
            "contact_messages": db.query(ContactMessage).count(),
            "social_shares": db.query(SocialShare).count(),
        },
        "files_included": [],
    }

    ml_files = [
        ("ml/training_report.json", os.path.join("app", "ml", "training_report.json")),
        ("ml/regressor_report.json", os.path.join("app", "ml", "regressor_report.json")),
        ("ml/self_training_history.json", os.path.join("app", "ml", "self_training_history.json")),
    ]

    db_file = _sqlite_path_from_db(db)
    tmp_db_copy: str | None = None
    try:
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            if db_file:
                fd, tmp_db_copy = tempfile.mkstemp(suffix=".db")
                os.close(fd)
                src_conn = sqlite3.connect(db_file)
                dst_conn = sqlite3.connect(tmp_db_copy)
                try:
                    src_conn.backup(dst_conn)
                finally:
                    dst_conn.close()
                    src_conn.close()
                zf.write(tmp_db_copy, arcname="database/highlights.db")
                manifest["files_included"].append("database/highlights.db")
            else:
                dump = {
                    "jobs": [{"id": j.id, "filename": j.filename, "status": j.status} for j in db.query(VideoJob).all()],
                    "clips": [{"id": c.id, "job_id": c.job_id, "score": c.highlight_score, "published": c.is_published} for c in db.query(HighlightClip).all()],
                    "invoices": [{"id": i.id, "number": i.invoice_number, "total": i.total_amount} for i in db.query(Invoice).all()],
                }
                zf.writestr("database/db_export.json", json.dumps(dump, indent=2))
                manifest["files_included"].append("database/db_export.json")

            for arc_name, disk_path in ml_files:
                if os.path.isfile(disk_path):
                    zf.write(disk_path, arcname=arc_name)
                    manifest["files_included"].append(arc_name)

            zf.writestr("backup_manifest.json", json.dumps(manifest, indent=2))
            manifest["files_included"].append("backup_manifest.json")
    finally:
        if tmp_db_copy and os.path.exists(tmp_db_copy):
            os.remove(tmp_db_copy)

    size_kb = round(os.path.getsize(zip_path) / 1024.0, 2)
    return {
        "filename": filename,
        "path": zip_path,
        "size_kb": size_kb,
        "created_at": manifest["created_at"],
        "counts": manifest["counts"],
        "files_included": manifest["files_included"],
    }


def list_backups(output_dir: str = BACKUPS_DIR) -> list[dict]:
    """List saved backup zip archives sorted newest first."""
    if not os.path.isdir(output_dir):
        return []
    rows = []
    for name in sorted(os.listdir(output_dir), reverse=True):
        if not name.endswith(".zip"):
            continue
        fp = os.path.join(output_dir, name)
        if not os.path.isfile(fp):
            continue
        st = os.stat(fp)
        rows.append({
            "filename": name,
            "size_kb": round(st.st_size / 1024.0, 2),
            "created_at": datetime.utcfromtimestamp(st.st_mtime).isoformat() + "Z",
        })
    return rows
