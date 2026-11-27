"""Shared serialization, billing, telemetry, and background job execution helpers."""

from datetime import datetime
import json
import os
import re
import traceback

import cv2
from sqlalchemy.orm import Session

from app.config import CLIPS_DIR, HOOK_KEYWORDS, RATE_PER_CLIP_INR
from app.database import SessionLocal
from app.ml.online_trainer import (
    HISTORY_PATH,
    SELF_TRAIN_DIR,
    run_self_training_round,
    save_upload_sample,
    update_publish_feedback,
)
from app.models import HighlightClip, Invoice, JobTelemetry, SocialShare, VideoJob
from app.services.video_processor import reload_highlight_net, run_extraction_pipeline

# In-memory live progress tracker per active VideoJob
JOB_PROGRESS: dict[int, dict] = {}


def to_web_path(path: str) -> str:
    return "/" + path.replace("\\", "/").lstrip("/")


def extract_matched_hooks(snippet: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", (snippet or "").lower())
    seen: list[str] = []
    for w in words:
        if w in HOOK_KEYWORDS and w not in seen:
            seen.append(w)
    return seen[:6]


def clip_to_dict(clip: HighlightClip) -> dict:
    virality_score = min(99, max(1, round((clip.highlight_score or 0.0) * 100)))
    duration_sec = round(max(0.0, clip.end_sec - clip.start_sec), 1)
    return {
        "id": clip.id,
        "job_id": clip.job_id,
        "clip_path": clip.clip_path,
        "clip_url": to_web_path(clip.clip_path),
        "url": to_web_path(clip.clip_path),
        "start_sec": clip.start_sec,
        "end_sec": clip.end_sec,
        "duration_sec": duration_sec,
        "highlight_score": clip.highlight_score,
        "score": clip.highlight_score,
        "virality_score": virality_score,
        "matched_hooks": extract_matched_hooks(clip.transcript_snippet),
        "transcript_snippet": clip.transcript_snippet,
        "snippet": clip.transcript_snippet,
        "is_published": clip.is_published,
        "published_at": clip.published_at.isoformat() if clip.published_at else None,
    }


def job_to_dict(job: VideoJob, sort_by: str = "score") -> dict:
    if sort_by == "timeline":
        clips = sorted(job.clips, key=lambda c: c.start_sec)
    else:
        clips = sorted(job.clips, key=lambda c: (-c.highlight_score, c.start_sec))

    default_pct = 100 if job.status == "COMPLETED" else (0 if job.status == "FAILED" else 10)
    progress = JOB_PROGRESS.get(
        job.id,
        {
            "stage": job.status,
            "progress_pct": default_pct,
            "detail": (
                f"Extracted {len(clips)} vertical highlight clips"
                if job.status == "COMPLETED"
                else ("Processing failed" if job.status == "FAILED" else "Queued for extraction...")
            ),
        },
    )

    return {
        "id": job.id,
        "job_id": job.id,
        "filename": job.filename,
        "filepath": job.filepath,
        "status": job.status,
        "stage": progress["stage"],
        "progress_pct": progress["progress_pct"],
        "stage_detail": progress["detail"],
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "clips": [clip_to_dict(c) for c in clips],
    }


def invoice_to_dict(inv: Invoice) -> dict:
    return {
        "id": inv.id,
        "invoice_number": inv.invoice_number,
        "published_clip_count": inv.published_clip_count,
        "rate_per_clip": inv.rate_per_clip,
        "total_amount": inv.total_amount,
        "total_amount_inr": inv.total_amount,
        "pdf_path": inv.pdf_path,
        "pdf_url": to_web_path(inv.pdf_path),
        "created_at": inv.created_at.isoformat() if inv.created_at else None,
    }


def billing_state(db: Session) -> tuple[dict, list[HighlightClip]]:
    total_clips = db.query(HighlightClip).count()
    published_clips = (
        db.query(HighlightClip)
        .filter(HighlightClip.is_published.is_(True))
        .order_by(HighlightClip.published_at.asc(), HighlightClip.id.asc())
        .all()
    )
    invoices = db.query(Invoice).order_by(Invoice.created_at.desc(), Invoice.id.desc()).all()
    already_invoiced_count = sum(inv.published_clip_count for inv in invoices)
    unbilled_clips = published_clips[already_invoiced_count:]
    pending_amount = round(len(unbilled_clips) * RATE_PER_CLIP_INR, 2)
    total_invoiced_amount = round(sum(inv.total_amount for inv in invoices), 2)

    summary = {
        "total_clips": total_clips,
        "published_count": len(published_clips),
        "already_invoiced_count": already_invoiced_count,
        "unbilled_count": len(unbilled_clips),
        "rate_per_clip": RATE_PER_CLIP_INR,
        "pending_amount": pending_amount,
        "total_invoiced_amount": total_invoiced_amount,
    }
    return summary, unbilled_clips


def folder_size_mb(folder: str) -> float:
    total_bytes = 0
    if not os.path.isdir(folder):
        return 0.0
    for root, _, files in os.walk(folder):
        for name in files:
            fp = os.path.join(root, name)
            if os.path.isfile(fp):
                total_bytes += os.path.getsize(fp)
    return round(total_bytes / (1024 * 1024), 2)


def probe_video_fallback(job: VideoJob) -> dict:
    """Build lightweight metadata if a job predates JobTelemetry."""
    meta = {
        "duration_sec": 0.0,
        "fps": 0.0,
        "width": 0,
        "height": 0,
        "file_size_mb": 0.0,
        "clip_duration_setting": 15,
        "top_k_setting": len(job.clips),
        "custom_keywords": [],
    }
    if job.filepath and os.path.exists(job.filepath):
        meta["file_size_mb"] = round(os.path.getsize(job.filepath) / (1024 * 1024), 2)
        cap = cv2.VideoCapture(job.filepath)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        meta["fps"] = round(fps, 2)
        meta["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        meta["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if fps > 0 and frames > 0:
            meta["duration_sec"] = round(frames / fps, 2)
        cap.release()
    return {
        "video_meta": meta,
        "timings_sec": {},
        "rms_timeline": [],
        "energy_spikes": [],
        "candidates": [],
        "whisper_segments": [],
        "face_tracking": [],
        "legacy": True,
    }


def parse_job_telemetry(job: VideoJob) -> dict:
    if job.telemetry and job.telemetry.telemetry_json:
        try:
            data = json.loads(job.telemetry.telemetry_json)
            data["legacy"] = False
            return data
        except json.JSONDecodeError:
            pass
    return probe_video_fallback(job)


def save_job_telemetry(db: Session, job_id: int, payload: dict) -> None:
    serialized = json.dumps(payload)
    row = db.query(JobTelemetry).filter(JobTelemetry.job_id == job_id).first()
    if row:
        row.telemetry_json = serialized
        row.updated_at = datetime.utcnow()
    else:
        db.add(JobTelemetry(job_id=job_id, telemetry_json=serialized))


def delete_job_and_files(db: Session, job: VideoJob) -> None:
    for clip in list(job.clips):
        db.query(SocialShare).filter(SocialShare.clip_id == clip.id).delete()
        if clip.clip_path and os.path.exists(clip.clip_path):
            os.remove(clip.clip_path)
        db.delete(clip)

    if job.telemetry:
        db.delete(job.telemetry)
    if job.filepath and os.path.exists(job.filepath):
        os.remove(job.filepath)

    job_id = job.id
    for ext in (".npz", ".json"):
        sp = os.path.join(SELF_TRAIN_DIR, f"job_{job_id}{ext}")
        if os.path.exists(sp):
            os.remove(sp)
    db.delete(job)
    db.commit()
    JOB_PROGRESS.pop(job_id, None)


def load_json_safe(path: str, default=None):
    """Read a JSON artifact from disk, returning default on missing or invalid JSON."""
    if not os.path.exists(path):
        return default
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def load_ml_reports() -> tuple[dict | None, dict | None, list]:
    """Load PyTorch training report, sklearn regressor report, and replay history."""
    trained_model = load_json_safe(os.path.join("app", "ml", "training_report.json"), None)
    regressor_report = load_json_safe(os.path.join("app", "ml", "regressor_report.json"), None)
    self_training_history = load_json_safe(HISTORY_PATH, [])
    if not isinstance(self_training_history, list):
        self_training_history = []
    return trained_model, regressor_report, self_training_history


def trigger_publish_self_training(job_id: int) -> None:
    """Update replay labels from creator publish choices and fine-tune the model."""
    db = SessionLocal()
    try:
        job = db.query(VideoJob).filter(VideoJob.id == job_id).first()
        if not job:
            return
        if update_publish_feedback(job_id, job.clips):
            res = run_self_training_round(trigger="clip_publish", job_id=job_id)
            if res.get("accepted"):
                reload_highlight_net()
    except Exception:
        traceback.print_exc()
    finally:
        db.close()


def process_video_job(
    job_id: int,
    video_path: str,
    clip_duration: int = 15,
    top_k: int = 3,
    custom_keywords: str | None = None,
) -> None:
    def update_progress(stage: str, pct: int, detail: str) -> None:
        JOB_PROGRESS[job_id] = {"stage": stage, "progress_pct": pct, "detail": detail}

    db = SessionLocal()
    telemetry_data: dict = {}
    self_train_capture: dict = {}
    try:
        clips_data = run_extraction_pipeline(
            video_path,
            job_id,
            output_dir=CLIPS_DIR,
            clip_duration=clip_duration,
            top_k=top_k,
            custom_keywords=custom_keywords,
            progress_callback=update_progress,
            telemetry_out=telemetry_data,
            self_train_capture=self_train_capture,
        )
        for c in clips_data:
            db.add(
                HighlightClip(
                    job_id=job_id,
                    clip_path=c["clip_path"],
                    start_sec=c["start_sec"],
                    end_sec=c["end_sec"],
                    highlight_score=c["highlight_score"],
                    transcript_snippet=c["transcript_snippet"],
                    is_published=False,
                )
            )

        job = db.query(VideoJob).filter(VideoJob.id == job_id).first()
        if job:
            job.status = "COMPLETED"

        if "features" in self_train_capture and "pseudo_targets" in self_train_capture and job:
            update_progress("SELF_TRAINING", 97, "Self-training model on uploaded video features...")
            save_upload_sample(
                job_id,
                job.filename,
                self_train_capture["features"],
                self_train_capture["pseudo_targets"],
            )
            st_res = run_self_training_round(trigger="video_upload", job_id=job_id)
            if st_res.get("accepted"):
                reload_highlight_net()
            telemetry_data["self_training"] = st_res

        save_job_telemetry(db, job_id, telemetry_data)
        db.commit()
        ver = telemetry_data.get("self_training", {}).get("model_version")
        ver_tag = f" · model v{ver}" if ver else ""
        update_progress("COMPLETED", 100, f"Ready — {len(clips_data)} vertical clips generated{ver_tag}")
    except Exception as exc:
        db.rollback()
        tb = traceback.format_exc()
        traceback.print_exc()
        job = db.query(VideoJob).filter(VideoJob.id == job_id).first()
        if job:
            job.status = "FAILED"
        telemetry_data["error"] = str(exc)
        telemetry_data["traceback"] = tb[-1500:]
        save_job_telemetry(db, job_id, telemetry_data)
        db.commit()
        update_progress("FAILED", 0, f"Extraction failed: {exc}")
    finally:
        db.close()
