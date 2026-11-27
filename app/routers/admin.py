"""Protected internal Admin Ops & Telemetry API routes."""

import csv
import hmac
import io
import json
import os

from fastapi import APIRouter, Body, Depends, Header, HTTPException
from fastapi.responses import FileResponse, Response
from sqlalchemy.orm import Session

from app.config import ADMIN_ACCESS_KEY, BACKUPS_DIR, CLIPS_DIR, INVOICES_DIR, STATIC_DIR, UPLOAD_DIR
from app.database import get_db
from app.ml.online_trainer import run_self_training_round
from app.models import ContactMessage, Invoice, SocialShare, VideoJob
from app.services.backup_service import create_backup_snapshot, list_backups
from app.services.state import (
    billing_state,
    delete_job_and_files,
    folder_size_mb,
    invoice_to_dict,
    job_to_dict,
    load_ml_reports,
    parse_job_telemetry,
)
from app.services.video_processor import get_model_version, reload_highlight_net

router = APIRouter(tags=["Admin Telemetry"])


def require_admin(x_admin_key: str | None = Header(default=None, alias="X-Admin-Key")) -> None:
    if not x_admin_key or not hmac.compare_digest(x_admin_key, ADMIN_ACCESS_KEY):
        raise HTTPException(status_code=401, detail="Unauthorized: invalid admin access key.")


@router.get("/admin")
def serve_admin_console():
    return FileResponse(os.path.join(STATIC_DIR, "admin.html"))


@router.post("/api/admin/auth")
def admin_login(payload: dict = Body(...)):
    key = str(payload.get("key", ""))
    if not hmac.compare_digest(key, ADMIN_ACCESS_KEY):
        raise HTTPException(status_code=401, detail="Invalid admin access key.")
    return {"authenticated": True}


@router.get("/api/admin/overview", dependencies=[Depends(require_admin)])
def admin_overview(db: Session = Depends(get_db)):
    jobs = db.query(VideoJob).order_by(VideoJob.created_at.desc(), VideoJob.id.desc()).all()
    billing_summary, _ = billing_state(db)
    invoices = db.query(Invoice).order_by(Invoice.created_at.desc(), Invoice.id.desc()).all()

    job_rows = []
    processing_times = []
    for job in jobs:
        tel = parse_job_telemetry(job)
        meta = tel.get("video_meta", {})
        timings = tel.get("timings_sec", {})
        spikes = tel.get("energy_spikes", [])
        total_t = timings.get("total")
        if isinstance(total_t, (int, float)) and total_t > 0:
            processing_times.append(total_t)

        base = job_to_dict(job)
        base.update({
            "video_meta": meta,
            "timings_sec": timings,
            "spike_count": len(spikes),
            "peak_energy": max((s.get("energy", 0.0) for s in spikes), default=0.0),
            "published_clip_count": sum(1 for c in job.clips if c.is_published),
            "has_telemetry": not tel.get("legacy", False),
            "error": tel.get("error"),
        })
        job_rows.append(base)

    storage = {
        "uploads_mb": folder_size_mb(UPLOAD_DIR),
        "clips_mb": folder_size_mb(CLIPS_DIR),
        "invoices_mb": folder_size_mb(INVOICES_DIR),
    }
    storage["total_mb"] = round(storage["uploads_mb"] + storage["clips_mb"] + storage["invoices_mb"], 2)

    system_kpis = {
        "total_jobs": len(jobs),
        "completed_jobs": sum(1 for j in jobs if j.status == "COMPLETED"),
        "processing_jobs": sum(1 for j in jobs if j.status == "PROCESSING"),
        "failed_jobs": sum(1 for j in jobs if j.status == "FAILED"),
        "avg_processing_sec": round(sum(processing_times) / len(processing_times), 2) if processing_times else 0.0,
        "total_revenue_inr": round(billing_summary["pending_amount"] + billing_summary["total_invoiced_amount"], 2),
        "storage": storage,
    }

    trained_model, regressor_report, self_training_history = load_ml_reports()
    backups = list_backups()
    contacts = db.query(ContactMessage).order_by(ContactMessage.created_at.desc(), ContactMessage.id.desc()).all()

    return {
        "kpis": system_kpis,
        "billing": billing_summary,
        "jobs": job_rows,
        "invoices": [invoice_to_dict(inv) for inv in invoices],
        "trained_model": trained_model,
        "regressor_report": regressor_report,
        "model_version": get_model_version(),
        "self_training_history": self_training_history,
        "backups": backups,
        "contacts": [
            {
                "id": c.id,
                "name": c.name,
                "email": c.email,
                "subject": c.subject,
                "message": c.message,
                "status": c.status,
                "created_at": c.created_at.isoformat() if c.created_at else None,
            }
            for c in contacts
        ],
        "social_shares_total": db.query(SocialShare).count(),
    }


@router.post("/api/admin/retrain", dependencies=[Depends(require_admin)])
def admin_retrain():
    res = run_self_training_round(trigger="manual_admin")
    if res.get("accepted"):
        reload_highlight_net()
    return res


@router.get("/api/admin/backups", dependencies=[Depends(require_admin)])
def admin_list_backups():
    return {"backups": list_backups()}


@router.post("/api/admin/backups/create", dependencies=[Depends(require_admin)])
def admin_create_backup(db: Session = Depends(get_db)):
    snap = create_backup_snapshot(db)
    return {
        "filename": snap["filename"],
        "size_kb": snap["size_kb"],
        "created_at": snap["created_at"],
        "counts": snap["counts"],
        "files_included": snap["files_included"],
        "download_url": f"/api/admin/backups/{snap['filename']}",
    }


@router.get("/api/admin/backups/{filename}", dependencies=[Depends(require_admin)])
def admin_download_backup(filename: str):
    safe = os.path.basename(filename)
    if safe != filename or not safe.endswith(".zip"):
        raise HTTPException(status_code=400, detail="Invalid backup filename.")
    path = os.path.join(BACKUPS_DIR, safe)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Backup file not found.")
    return FileResponse(path, media_type="application/zip", filename=safe)


@router.patch("/api/admin/contacts/{msg_id}", dependencies=[Depends(require_admin)])
def admin_update_contact(msg_id: int, payload: dict = Body(...), db: Session = Depends(get_db)):
    row = db.query(ContactMessage).filter(ContactMessage.id == msg_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Contact message not found.")
    status = str(payload.get("status", "RESOLVED")).upper()
    if status not in {"OPEN", "RESOLVED"}:
        raise HTTPException(status_code=400, detail="Status must be OPEN or RESOLVED.")
    row.status = status
    db.commit()
    return {"id": row.id, "status": row.status}


@router.get("/api/admin/jobs/{job_id}/export", dependencies=[Depends(require_admin)])
def admin_export_job_telemetry(job_id: int, db: Session = Depends(get_db)):
    job = db.query(VideoJob).filter(VideoJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Video job not found.")
    data = job_to_dict(job)
    data["telemetry"] = parse_job_telemetry(job)
    body = json.dumps(data, indent=2)
    return Response(
        content=body,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="job_{job_id}_telemetry.json"'},
    )


@router.get("/api/admin/export/billing.csv", dependencies=[Depends(require_admin)])
def admin_export_billing_csv(db: Session = Depends(get_db)):
    invoices = db.query(Invoice).order_by(Invoice.created_at.desc(), Invoice.id.desc()).all()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Invoice Number", "Clips Billed", "Rate (INR)", "Total (INR)", "Created UTC", "PDF Path"])
    for inv in invoices:
        writer.writerow([
            inv.invoice_number,
            inv.published_clip_count,
            inv.rate_per_clip,
            inv.total_amount,
            inv.created_at.isoformat() if inv.created_at else "",
            inv.pdf_path,
        ])
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="clipping_billing_ledger.csv"'},
    )


@router.get("/api/admin/jobs/{job_id}", dependencies=[Depends(require_admin)])
def admin_job_detail(job_id: int, db: Session = Depends(get_db)):
    job = db.query(VideoJob).filter(VideoJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Video job not found.")
    data = job_to_dict(job)
    data["telemetry"] = parse_job_telemetry(job)
    return data


@router.delete("/api/admin/jobs/{job_id}", dependencies=[Depends(require_admin)])
def admin_delete_job(job_id: int, force: bool = False, db: Session = Depends(get_db)):
    job = db.query(VideoJob).filter(VideoJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Video job not found.")
    if not force and any(c.is_published for c in job.clips):
        raise HTTPException(
            status_code=400,
            detail="Job has published clips. Pass ?force=true to override.",
        )

    delete_job_and_files(db, job)
    return {"deleted_job_id": job_id}
