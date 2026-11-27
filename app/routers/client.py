"""Client-facing Studio API routes and UI serving."""

from datetime import datetime
import os
import shutil
import urllib.parse
import uuid

from fastapi import APIRouter, BackgroundTasks, Body, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.config import INVOICES_DIR, RATE_PER_CLIP_INR, STATIC_DIR, UPLOAD_DIR
from app.database import get_db
from app.models import ContactMessage, HighlightClip, Invoice, SocialShare, VideoJob
from app.services.invoice_generator import generate_invoice_pdf
from app.services.state import (
    JOB_PROGRESS,
    billing_state,
    clip_to_dict,
    delete_job_and_files,
    invoice_to_dict,
    job_to_dict,
    load_ml_reports,
    parse_job_telemetry,
    process_video_job,
    trigger_publish_self_training,
)
from app.services.video_processor import get_model_version

router = APIRouter(tags=["Client Studio"])


@router.get("/")
def serve_dashboard():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@router.post("/upload")
def upload_and_extract(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    clip_duration: int = Form(default=15, ge=5, le=60),
    top_k: int = Form(default=3, ge=1, le=8),
    keywords: str = Form(default=""),
    db: Session = Depends(get_db),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    safe_name = os.path.basename(file.filename)
    unique_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"
    file_path = os.path.join(UPLOAD_DIR, unique_name)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    job = VideoJob(filename=safe_name, filepath=file_path, status="PROCESSING")
    db.add(job)
    db.commit()
    db.refresh(job)

    JOB_PROGRESS[job.id] = {
        "stage": "QUEUED",
        "progress_pct": 8,
        "detail": "Video uploaded. Starting multimodal AI pipeline...",
    }

    background_tasks.add_task(
        process_video_job,
        job.id,
        file_path,
        clip_duration,
        top_k,
        keywords,
    )
    return job_to_dict(job)


@router.get("/jobs")
def list_jobs(sort_by: str = "score", db: Session = Depends(get_db)):
    jobs = db.query(VideoJob).order_by(VideoJob.created_at.desc(), VideoJob.id.desc()).all()
    return [job_to_dict(j, sort_by=sort_by) for j in jobs]


@router.get("/jobs/{job_id}")
def get_job(job_id: int, sort_by: str = "score", db: Session = Depends(get_db)):
    job = db.query(VideoJob).filter(VideoJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Video job not found.")
    return job_to_dict(job, sort_by=sort_by)


@router.delete("/jobs/{job_id}")
def delete_job(job_id: int, db: Session = Depends(get_db)):
    job = db.query(VideoJob).filter(VideoJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Video job not found.")
    if any(c.is_published for c in job.clips):
        raise HTTPException(
            status_code=400,
            detail="Cannot delete a project with published/billed clips.",
        )

    delete_job_and_files(db, job)
    return {"deleted_job_id": job_id}


@router.post("/clips/{clip_id}/publish")
def publish_clip(
    clip_id: int,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    clip = db.query(HighlightClip).filter(HighlightClip.id == clip_id).first()
    if not clip:
        raise HTTPException(status_code=404, detail="Clip not found")

    if not clip.is_published:
        clip.is_published = True
        clip.published_at = datetime.utcnow()
        db.commit()
        db.refresh(clip)
        background_tasks.add_task(trigger_publish_self_training, clip.job_id)

    summary, _ = billing_state(db)
    return {
        "clip": clip_to_dict(clip),
        "billing": summary,
        "clip_id": clip.id,
        "is_published": clip.is_published,
        "charge_added_inr": RATE_PER_CLIP_INR,
        "total_published_clips": summary["published_count"],
        "running_bill_inr": summary["pending_amount"],
    }


@router.post("/jobs/{job_id}/publish-all")
def publish_all_job_clips(
    job_id: int,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    job = db.query(VideoJob).filter(VideoJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Video job not found.")

    newly_published = 0
    now = datetime.utcnow()
    for clip in job.clips:
        if not clip.is_published:
            clip.is_published = True
            clip.published_at = now
            newly_published += 1
    db.commit()
    if newly_published > 0:
        background_tasks.add_task(trigger_publish_self_training, job_id)

    summary, _ = billing_state(db)
    return {
        "job_id": job_id,
        "newly_published": newly_published,
        "billing": summary,
    }


@router.get("/billing")
def get_billing(db: Session = Depends(get_db)):
    summary, _ = billing_state(db)
    invoices = db.query(Invoice).order_by(Invoice.created_at.desc(), Invoice.id.desc()).all()
    return {
        "summary": summary,
        "invoices": [invoice_to_dict(inv) for inv in invoices],
    }


@router.post("/invoices/generate")
def create_invoice(db: Session = Depends(get_db)):
    _, unbilled_clips = billing_state(db)
    if not unbilled_clips:
        raise HTTPException(status_code=400, detail="No unbilled published clips available to invoice.")

    inv_number = f"INV-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4].upper()}"
    pdf_path, total_amount = generate_invoice_pdf(inv_number, unbilled_clips, output_dir=INVOICES_DIR)

    invoice = Invoice(
        invoice_number=inv_number,
        published_clip_count=len(unbilled_clips),
        rate_per_clip=RATE_PER_CLIP_INR,
        total_amount=total_amount,
        pdf_path=pdf_path,
    )
    db.add(invoice)
    db.commit()
    db.refresh(invoice)

    summary, _ = billing_state(db)
    inv_dict = invoice_to_dict(invoice)
    return {
        "invoice": inv_dict,
        "summary": summary,
        "invoice_number": invoice.invoice_number,
        "published_clip_count": invoice.published_clip_count,
        "total_amount_inr": invoice.total_amount,
        "pdf_url": inv_dict["pdf_url"],
    }


@router.get("/system/info")
def get_system_info(db: Session = Depends(get_db)):
    """Expose live AI model training stats, regressor metrics, and system counts."""
    trained_model, regressor_report, self_training_history = load_ml_reports()
    summary, _ = billing_state(db)
    return {
        "brand": "clipping.in",
        "model_version": get_model_version(),
        "rate_per_clip_inr": RATE_PER_CLIP_INR,
        "counts": {
            "total_jobs": db.query(VideoJob).count(),
            "completed_jobs": db.query(VideoJob).filter(VideoJob.status == "COMPLETED").count(),
            "total_clips": summary["total_clips"],
            "published_clips": summary["published_count"],
            "total_invoices": db.query(Invoice).count(),
            "social_shares": db.query(SocialShare).count(),
        },
        "trained_model": trained_model,
        "regressor_report": regressor_report,
        "self_training_history": self_training_history[:10],
    }


@router.get("/clips/{clip_id}/telemetry")
def get_clip_telemetry(clip_id: int, db: Session = Depends(get_db)):
    """Return AI scoring breakdown, matched hooks, and share history for a specific clip."""
    clip = db.query(HighlightClip).filter(HighlightClip.id == clip_id).first()
    if not clip:
        raise HTTPException(status_code=404, detail="Clip not found.")

    tel = parse_job_telemetry(clip.job) if clip.job else {}
    matched_candidate = None
    for cand in tel.get("candidates", []):
        if abs(float(cand.get("start", -1)) - clip.start_sec) <= 1.0 and abs(float(cand.get("end", -1)) - clip.end_sec) <= 1.0:
            matched_candidate = cand
            break

    shares = (
        db.query(SocialShare)
        .filter(SocialShare.clip_id == clip_id)
        .order_by(SocialShare.shared_at.desc(), SocialShare.id.desc())
        .all()
    )
    payload = clip_to_dict(clip)
    payload.update({
        "job_filename": clip.job.filename if clip.job else None,
        "model_version": get_model_version(),
        "candidate": matched_candidate,
        "energy_spikes_nearby": [
            s for s in tel.get("energy_spikes", [])
            if clip.start_sec - 1 <= float(s.get("sec", -99)) <= clip.end_sec + 1
        ],
        "shares": [
            {
                "id": sh.id,
                "platform": sh.platform,
                "caption": sh.caption,
                "shared_at": sh.shared_at.isoformat() if sh.shared_at else None,
            }
            for sh in shares
        ],
    })
    return payload


@router.post("/clips/{clip_id}/share")
def share_clip_social(
    clip_id: int,
    background_tasks: BackgroundTasks,
    payload: dict = Body(...),
    db: Session = Depends(get_db),
):
    """Persist a social media share/export action for a clip and return launch link."""
    clip = db.query(HighlightClip).filter(HighlightClip.id == clip_id).first()
    if not clip:
        raise HTTPException(status_code=404, detail="Clip not found.")

    platform = str(payload.get("platform", "youtube")).strip().lower()
    if platform not in {"youtube", "instagram", "linkedin", "x", "clipboard"}:
        raise HTTPException(status_code=400, detail="Unsupported social platform.")

    caption = str(payload.get("caption", "")).strip() or (clip.transcript_snippet or "Watch this AI highlight cut!")
    auto_publish = bool(payload.get("auto_publish", False))

    if auto_publish and not clip.is_published:
        clip.is_published = True
        clip.published_at = datetime.utcnow()
        background_tasks.add_task(trigger_publish_self_training, clip.job_id)

    share_row = SocialShare(clip_id=clip_id, platform=platform, caption=caption[:500])
    db.add(share_row)
    db.commit()
    db.refresh(share_row)

    encoded = urllib.parse.quote(caption[:240])
    intent_urls = {
        "youtube": "https://studio.youtube.com/",
        "instagram": "https://www.instagram.com/",
        "linkedin": f"https://www.linkedin.com/feed/?shareActive=true&mini=true&text={encoded}",
        "x": f"https://twitter.com/intent/tweet?text={encoded}",
        "clipboard": None,
    }
    total_shares = db.query(SocialShare).filter(SocialShare.clip_id == clip_id).count()
    summary, _ = billing_state(db)
    return {
        "share_id": share_row.id,
        "clip_id": clip_id,
        "platform": platform,
        "caption": caption,
        "intent_url": intent_urls[platform],
        "clip_shares_count": total_shares,
        "clip_is_published": clip.is_published,
        "billing": summary,
    }


@router.post("/contact")
def submit_contact_message(payload: dict = Body(...), db: Session = Depends(get_db)):
    """Save a contact or demo inquiry message to SQLite for Admin Console review."""
    name = str(payload.get("name", "")).strip()
    email = str(payload.get("email", "")).strip()
    subject = str(payload.get("subject", "")).strip() or "General Demo Inquiry"
    message = str(payload.get("message", "")).strip()

    if len(name) < 2 or "@" not in email or len(message) < 5:
        raise HTTPException(
            status_code=400,
            detail="Provide a valid name, email address, and message (min 5 chars).",
        )

    row = ContactMessage(name=name[:100], email=email[:120], subject=subject[:160], message=message[:2000])
    db.add(row)
    db.commit()
    db.refresh(row)
    return {
        "id": row.id,
        "status": row.status,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "detail": "Inquiry saved cleanly and delivered to the Admin Ops Console.",
    }
