"""Unit and pipeline integration tests for clipping.in."""

import json
import os
import shutil
import subprocess
import tempfile
import types
import unittest
from unittest import mock

import cv2
import joblib
import numpy as np
import soundfile as sf
import torch
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import ADMIN_ACCESS_KEY, RATE_PER_CLIP_INR, ensure_ffmpeg_on_path
from app.database import Base
from app.ml import online_trainer
from app.ml.model import FEATURE_NAMES, MRHiSumHighlightNet
from app.models import ContactMessage, HighlightClip, Invoice, SocialShare, VideoJob
from app.routers.admin import admin_update_contact, require_admin
from app.routers.client import (
    get_clip_telemetry,
    get_system_info,
    share_clip_social,
    submit_contact_message,
)
from app.services.backup_service import create_backup_snapshot, list_backups
from app.services.invoice_generator import generate_invoice_pdf
from app.services.state import billing_state, clip_to_dict
from app.services.video_processor import run_extraction_pipeline


class ClippingProjectTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=self.engine)
        self.Session = sessionmaker(bind=self.engine)

    def tearDown(self):
        Base.metadata.drop_all(bind=self.engine)
        self.engine.dispose()

    def test_billing_state_tracks_unbilled_published_clips(self):
        db = self.Session()
        try:
            job = VideoJob(filename="lecture.mp4", filepath="uploads/lecture.mp4", status="COMPLETED")
            db.add(job)
            db.commit()
            db.refresh(job)

            c1 = HighlightClip(job_id=job.id, clip_path="clips/c1.mp4", start_sec=0, end_sec=15, highlight_score=0.81, is_published=True)
            c2 = HighlightClip(job_id=job.id, clip_path="clips/c2.mp4", start_sec=20, end_sec=35, highlight_score=0.62, is_published=True)
            c3 = HighlightClip(job_id=job.id, clip_path="clips/c3.mp4", start_sec=40, end_sec=55, highlight_score=0.45, is_published=False)
            db.add_all([c1, c2, c3])
            db.commit()

            summary, unbilled = billing_state(db)
            self.assertEqual(summary["total_clips"], 3)
            self.assertEqual(summary["published_count"], 2)
            self.assertEqual(summary["unbilled_count"], 2)
            self.assertEqual(summary["pending_amount"], 2 * RATE_PER_CLIP_INR)
            self.assertEqual(len(unbilled), 2)

            db.add(Invoice(
                invoice_number="INV-UNIT-1",
                published_clip_count=1,
                rate_per_clip=RATE_PER_CLIP_INR,
                total_amount=RATE_PER_CLIP_INR,
                pdf_path="invoices/INV-UNIT-1.pdf",
            ))
            db.commit()

            summary_after, unbilled_after = billing_state(db)
            self.assertEqual(summary_after["already_invoiced_count"], 1)
            self.assertEqual(summary_after["unbilled_count"], 1)
            self.assertEqual(summary_after["pending_amount"], RATE_PER_CLIP_INR)
            self.assertEqual(len(unbilled_after), 1)
        finally:
            db.close()

    def test_clip_serialization_computes_virality_and_hooks(self):
        clip = HighlightClip(
            id=7,
            job_id=1,
            clip_path="clips\\job_1_clip_1.mp4",
            start_sec=10.0,
            end_sec=25.0,
            highlight_score=0.78,
            transcript_snippet="The secret AI mistake founders never notice.",
            is_published=False,
        )
        payload = clip_to_dict(clip)
        self.assertEqual(payload["url"], "/clips/job_1_clip_1.mp4")
        self.assertEqual(payload["virality_score"], 78)
        self.assertEqual(payload["duration_sec"], 15.0)
        self.assertIn("secret", payload["matched_hooks"])
        self.assertIn("ai", payload["matched_hooks"])

    def test_admin_auth_guard(self):
        with self.assertRaises(HTTPException) as ctx_none:
            require_admin(None)
        self.assertEqual(ctx_none.exception.status_code, 401)

        with self.assertRaises(HTTPException) as ctx_bad:
            require_admin("wrong-secret")
        self.assertEqual(ctx_bad.exception.status_code, 401)

        require_admin(ADMIN_ACCESS_KEY)

    def test_generate_invoice_pdf_creates_valid_a4_pdf(self):
        tmp = tempfile.mkdtemp()
        try:
            clips = [
                types.SimpleNamespace(id=1, clip_path="clips/a.mp4", start_sec=0.0, end_sec=15.0),
                types.SimpleNamespace(id=2, clip_path="clips/b.mp4", start_sec=20.0, end_sec=35.0),
            ]
            pdf_path, total = generate_invoice_pdf("INV-TEST-UNIT", clips, output_dir=tmp)
            self.assertEqual(total, 2 * RATE_PER_CLIP_INR)
            with open(pdf_path, "rb") as f:
                raw = f.read()
            self.assertTrue(raw.startswith(b"%PDF-"))
            self.assertGreater(len(raw), 1000)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_extraction_pipeline_reframes_and_captures_telemetry(self):
        ensure_ffmpeg_on_path()
        tmp = tempfile.mkdtemp()
        try:
            vid_silent = os.path.join(tmp, "silent.mp4")
            wav_path = os.path.join(tmp, "tone.wav")
            vid_path = os.path.join(tmp, "sample.mp4")
            out_dir = os.path.join(tmp, "clips")

            writer = cv2.VideoWriter(vid_silent, cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (640, 360))
            for _ in range(45):
                writer.write(np.zeros((360, 640, 3), dtype=np.uint8))
            writer.release()

            t = np.linspace(0, 3, 48000)
            sf.write(wav_path, 0.25 * np.sin(2 * np.pi * 440 * t), 16000)
            subprocess.run(
                ["ffmpeg", "-y", "-i", vid_silent, "-i", wav_path, "-c:v", "libx264", "-c:a", "aac", "-shortest", vid_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )

            telemetry: dict = {}
            clips = run_extraction_pipeline(vid_path, 9998, output_dir=out_dir, telemetry_out=telemetry)
            self.assertEqual(len(clips), 1)

            cap = cv2.VideoCapture(clips[0]["clip_path"])
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            self.assertEqual((w, h), (202, 360))
            self.assertTrue(telemetry["model_used"].startswith("MRHiSumHighlightNet"))
            self.assertNotEqual(telemetry["regressor_used"], "None")
            self.assertGreater(telemetry["timings_sec"]["total"], 0)
            self.assertGreaterEqual(len(telemetry["rms_timeline"]), 1)
            self.assertGreaterEqual(len(telemetry["energy_spikes"]), 1)
            self.assertEqual(len(telemetry["face_tracking"]), 1)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_mrhisum_trained_checkpoint_and_report(self):
        ckpt_path = os.path.join("app", "ml", "mrhisum_highlight_net.pt")
        report_path = os.path.join("app", "ml", "training_report.json")
        self.assertTrue(os.path.exists(ckpt_path))
        self.assertTrue(os.path.exists(report_path))

        with open(report_path, encoding="utf-8") as f:
            report = json.load(f)
        self.assertGreaterEqual(report["total_videos_trained"], 30)
        self.assertGreater(report["metrics"]["val_map50"], 0.0)

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        net = MRHiSumHighlightNet(in_dim=len(FEATURE_NAMES), hidden_dims=tuple(ckpt["hidden_dims"]))
        net.load_state_dict(ckpt["model_state_dict"])
        net.eval()
        with torch.no_grad():
            out = net(torch.rand(12, len(FEATURE_NAMES)))
        self.assertEqual(tuple(out.shape), (12,))
        self.assertTrue(bool((out >= 0.0).all() and (out <= 1.0).all()))

    def test_sklearn_regressor_artifact_and_metrics(self):
        pkl_path = os.path.join("app", "ml", "highlight_regressor.pkl")
        rep_path = os.path.join("app", "ml", "regressor_report.json")
        self.assertTrue(os.path.exists(pkl_path))
        self.assertTrue(os.path.exists(rep_path))

        bundle = joblib.load(pkl_path)
        reg = bundle["model"]
        preds = np.clip(reg.predict(np.random.rand(10, len(FEATURE_NAMES)).astype(np.float32)), 0.0, 1.0)
        self.assertEqual(preds.shape, (10,))

        with open(rep_path, encoding="utf-8") as f:
            rep = json.load(f)
        self.assertGreaterEqual(rep["total_videos"], 30)
        for metric_key in ("mse", "rmse", "mae", "r2_score"):
            self.assertIn(metric_key, rep["val_metrics"])

    def test_online_self_training_replay_round(self):
        tmp = tempfile.mkdtemp()
        try:
            ckpt_copy = os.path.join(tmp, "ckpt.pt")
            shutil.copyfile(os.path.join("app", "ml", "mrhisum_highlight_net.pt"), ckpt_copy)
            report_copy = os.path.join(tmp, "report.json")
            shutil.copyfile(os.path.join("app", "ml", "training_report.json"), report_copy)
            hist_copy = os.path.join(tmp, "history.json")
            reg_copy = os.path.join(tmp, "reg.pkl")
            shutil.copyfile(os.path.join("app", "ml", "highlight_regressor.pkl"), reg_copy)
            reg_rep_copy = os.path.join(tmp, "reg_rep.json")
            shutil.copyfile(os.path.join("app", "ml", "regressor_report.json"), reg_rep_copy)
            st_dir = os.path.join(tmp, "self_train")

            with (
                mock.patch.object(online_trainer, "CHECKPOINT_PATH", ckpt_copy),
                mock.patch.object(online_trainer, "REPORT_PATH", report_copy),
                mock.patch.object(online_trainer, "HISTORY_PATH", hist_copy),
                mock.patch.object(online_trainer, "REGRESSOR_PKL_PATH", reg_copy),
                mock.patch.object(online_trainer, "REGRESSOR_REPORT_PATH", reg_rep_copy),
                mock.patch.object(online_trainer, "SELF_TRAIN_DIR", st_dir),
            ):
                feats = np.random.rand(20, len(FEATURE_NAMES)).astype(np.float32)
                pseudo = np.full(20, 0.5, dtype=np.float32)
                online_trainer.save_upload_sample(101, "sample.mp4", feats, pseudo)

                clips = [
                    types.SimpleNamespace(start_sec=0.0, end_sec=10.0, is_published=True),
                    types.SimpleNamespace(start_sec=10.0, end_sec=20.0, is_published=False),
                ]
                self.assertTrue(online_trainer.update_publish_feedback(101, clips))

                res = online_trainer.run_self_training_round(trigger="unit_test", job_id=101, epochs=3)
                self.assertIn(res["status"], ("UPDATED", "REJECTED_BY_VAL_GATE"))
                self.assertEqual(res["user_videos_in_buffer"], 1)
                self.assertEqual(res["published_feedback_clips"], 1)
                self.assertTrue(os.path.exists(hist_copy))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_backup_snapshot_creates_zip_and_manifest(self):
        tmp = tempfile.mkdtemp()
        try:
            db = self.Session()
            try:
                job = VideoJob(filename="demo.mp4", filepath="uploads/demo.mp4", status="COMPLETED")
                db.add(job)
                db.commit()
                snap = create_backup_snapshot(db, output_dir=tmp)
                self.assertTrue(snap["filename"].endswith(".zip"))
                self.assertTrue(os.path.isfile(snap["path"]))
                listed = list_backups(output_dir=tmp)
                self.assertEqual(len(listed), 1)
                import zipfile
                with zipfile.ZipFile(snap["path"], "r") as zf:
                    names = zf.namelist()
                self.assertIn("backup_manifest.json", names)
                self.assertEqual(snap["counts"]["video_jobs"], 1)
            finally:
                db.close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_contact_social_share_and_system_info_routes(self):
        from fastapi import BackgroundTasks
        db = self.Session()
        try:
            job = VideoJob(filename="viva.mp4", filepath="uploads/viva.mp4", status="COMPLETED")
            db.add(job)
            db.commit()
            db.refresh(job)

            clip = HighlightClip(
                job_id=job.id,
                clip_path="clips/viva_1.mp4",
                start_sec=5.0,
                end_sec=20.0,
                highlight_score=0.84,
                transcript_snippet="The secret AI trick for highlights",
                is_published=False,
            )
            db.add(clip)
            db.commit()
            db.refresh(clip)

            bg = BackgroundTasks()
            share_res = share_clip_social(
                clip.id,
                bg,
                {"platform": "youtube", "caption": "Check this cut! #Shorts", "auto_publish": True},
                db=db,
            )
            self.assertEqual(share_res["platform"], "youtube")
            self.assertTrue(share_res["clip_is_published"])
            self.assertEqual(share_res["clip_shares_count"], 1)
            self.assertEqual(share_res["billing"]["pending_amount"], RATE_PER_CLIP_INR)

            tel = get_clip_telemetry(clip.id, db=db)
            self.assertEqual(len(tel["shares"]), 1)
            self.assertEqual(tel["virality_score"], 84)

            msg = submit_contact_message(
                {"name": "Prof. Rao", "email": "rao@college.edu", "subject": "Viva Demo", "message": "Great 3D NLE UI and ML setup!"},
                db=db,
            )
            self.assertEqual(msg["status"], "OPEN")
            updated = admin_update_contact(msg["id"], {"status": "RESOLVED"}, db=db)
            self.assertEqual(updated["status"], "RESOLVED")

            info = get_system_info(db=db)
            self.assertEqual(info["brand"], "clipping.in")
            self.assertEqual(info["counts"]["social_shares"], 1)
            self.assertIsNotNone(info["trained_model"])
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
