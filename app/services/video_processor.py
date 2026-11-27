"""Multimodal AI highlight extraction, trained MR.HiSum scoring, OpenCV 9:16 face tracking, and FFmpeg muxing."""

import os
import re
import subprocess
import threading
import time

import cv2
import joblib
import numpy as np
import torch
import whisper

from app.config import CLIPS_DIR, HOOK_KEYWORDS, UPLOAD_DIR, WHISPER_MODEL_NAME, ensure_ffmpeg_on_path
from app.ml.features import extract_multimodal_features
from app.ml.model import FEATURE_NAMES, MRHiSumHighlightNet

ensure_ffmpeg_on_path()

# Load Whisper model once at module startup for fast inference across jobs
whisper_model = whisper.load_model(WHISPER_MODEL_NAME)

CHECKPOINT_PATH = os.path.join("app", "ml", "mrhisum_highlight_net.pt")
REGRESSOR_PATH = os.path.join("app", "ml", "highlight_regressor.pkl")
_MODEL_LOCK = threading.Lock()
_MODEL_VERSION = 1


def _load_trained_highlight_net() -> tuple[MRHiSumHighlightNet | None, int]:
    if not os.path.exists(CHECKPOINT_PATH):
        return None, 0
    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    hidden_dims = tuple(ckpt.get("hidden_dims", (64, 32)))
    in_dim = len(ckpt.get("feature_names", FEATURE_NAMES))
    net = MRHiSumHighlightNet(in_dim=in_dim, hidden_dims=hidden_dims)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()
    return net, int(ckpt.get("model_version", 1))


def _load_trained_regressor() -> tuple[object | None, str]:
    if not os.path.exists(REGRESSOR_PATH):
        return None, "None"
    bundle = joblib.load(REGRESSOR_PATH)
    return bundle.get("model"), str(bundle.get("model_name", "SklearnRegressor"))


highlight_net, _MODEL_VERSION = _load_trained_highlight_net()
highlight_regressor, _REGRESSOR_NAME = _load_trained_regressor()


def get_model_version() -> int:
    with _MODEL_LOCK:
        return _MODEL_VERSION


def reload_highlight_net() -> int:
    """Thread-safely hot-reload updated PyTorch and scikit-learn models after self-training."""
    global highlight_net, _MODEL_VERSION, highlight_regressor, _REGRESSOR_NAME
    new_net, new_ver = _load_trained_highlight_net()
    new_reg, new_reg_name = _load_trained_regressor()
    with _MODEL_LOCK:
        highlight_net = new_net
        _MODEL_VERSION = new_ver
        highlight_regressor = new_reg
        _REGRESSOR_NAME = new_reg_name
        return _MODEL_VERSION


def extract_audio(video_path: str, audio_path: str) -> None:
    """Extract a 16kHz mono PCM WAV track from a video file using FFmpeg."""
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        audio_path,
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def compute_multimodal_highlights(
    video_path: str,
    audio_path: str,
    clip_duration: int = 15,
    top_k: int = 3,
    custom_keywords: set[str] | None = None,
    progress_callback=None,
    telemetry_out: dict | None = None,
    self_train_capture: dict | None = None,
) -> list[dict]:
    """Score sliding windows using trained MRHiSumHighlightNet fused with Librosa & Whisper hooks."""
    active_keywords = HOOK_KEYWORDS | (custom_keywords or set())
    if progress_callback:
        progress_callback("TRANSCRIBING_WHISPER", 35, "Transcribing speech and extracting hooks with Whisper AI...")

    t_whisper_start = time.perf_counter()
    result = whisper_model.transcribe(audio_path, fp16=False)
    segments = result.get("segments", [])
    whisper_elapsed = round(time.perf_counter() - t_whisper_start, 3)

    whisper_segments = [
        {
            "start": round(float(seg.get("start", 0.0)), 2),
            "end": round(float(seg.get("end", 0.0)), 2),
            "text": seg.get("text", "").strip(),
        }
        for seg in segments
        if seg.get("text", "").strip()
    ]

    if progress_callback:
        progress_callback("ANALYZING_AUDIO", 55, "Running multimodal feature extraction & MR.HiSum neural scorer...")

    t_rms_start = time.perf_counter()
    features, feat_meta = extract_multimodal_features(
        video_path,
        audio_path,
        whisper_segments,
        custom_keywords=custom_keywords,
    )
    total_duration = feat_meta["total_duration"]
    rms_norm = feat_meta["rms_norm"]
    rms_elapsed = round(time.perf_counter() - t_rms_start, 3)

    neural_scores: np.ndarray | None = None
    reg_scores: np.ndarray | None = None
    model_used = "HeuristicFusion"
    regressor_used = "None"
    with _MODEL_LOCK:
        active_net = highlight_net
        active_ver = _MODEL_VERSION
        active_reg = highlight_regressor
        active_reg_name = _REGRESSOR_NAME
    if active_net is not None and len(features) > 0:
        with torch.no_grad():
            neural_scores = active_net(torch.tensor(features, dtype=torch.float32)).numpy()
        model_used = f"MRHiSumHighlightNet (v{active_ver})"
    if active_reg is not None and len(features) > 0:
        reg_scores = np.clip(active_reg.predict(features), 0.0, 1.0).astype(np.float32)
        regressor_used = active_reg_name

    if self_train_capture is not None and len(features) > 0:
        base_n = neural_scores if neural_scores is not None else rms_norm
        base_r = reg_scores if reg_scores is not None else base_n
        pseudo = np.clip(0.4 * base_n + 0.25 * base_r + 0.2 * features[:, 2] + 0.15 * features[:, 9], 0.0, 1.0)
        self_train_capture["features"] = features
        self_train_capture["pseudo_targets"] = pseudo.astype(np.float32)

    raw_timeline = [{"sec": int(idx), "energy": round(float(val), 4)} for idx, val in enumerate(rms_norm)]
    step_ds = max(1, len(raw_timeline) // 300) if len(raw_timeline) > 300 else 1
    rms_timeline = raw_timeline[::step_ds]

    energy_spikes = sorted(
        [pt for pt in raw_timeline if pt["energy"] >= 0.65],
        key=lambda pt: pt["energy"],
        reverse=True,
    )[:12]
    if not energy_spikes and raw_timeline:
        energy_spikes = sorted(raw_timeline, key=lambda pt: pt["energy"], reverse=True)[:5]

    if total_duration < clip_duration + 1:
        full_text = " ".join(seg["text"] for seg in whisper_segments).strip() or "Full short clip"
        words = set(re.findall(r"[a-z0-9]+", full_text.lower()))
        matched = sorted(words.intersection(active_keywords))
        mean_audio = round(float(np.mean(rms_norm)) if len(rms_norm) else 0.0, 3)
        mean_neural = round(float(np.mean(neural_scores)) if neural_scores is not None else mean_audio, 3)
        mean_reg = round(float(np.mean(reg_scores)) if reg_scores is not None else mean_audio, 3)
        short_score = round(min(0.99, max(0.55, 0.40 * mean_neural + 0.25 * mean_reg + 0.35 * max(mean_audio, 0.7))), 3)
        selected = [{"start": 0.0, "end": round(total_duration, 2), "score": short_score, "text": full_text[:200]}]
        if telemetry_out is not None:
            telemetry_out.update({
                "model_used": model_used,
                "regressor_used": regressor_used,
                "audio_duration_sec": round(float(total_duration), 2),
                "rms_timeline": rms_timeline,
                "energy_spikes": sorted(energy_spikes, key=lambda x: x["sec"]),
                "whisper_segments": whisper_segments,
                "candidates": [{
                    "start": 0.0,
                    "end": round(total_duration, 2),
                    "neural_score": mean_neural,
                    "regressor_score": mean_reg,
                    "audio_score": mean_audio,
                    "text_score": min(len(matched) * 0.25, 1.0),
                    "score": short_score,
                    "matched_keywords": matched,
                    "selected": True,
                    "text": full_text[:200],
                }],
                "timings_sub": {
                    "librosa_rms_sec": rms_elapsed,
                    "whisper_transcribe_sec": whisper_elapsed,
                    "scoring_fusion_sec": 0.0,
                },
            })
        return selected

    t_score_start = time.perf_counter()
    candidates = []
    step = 5
    for start_sec in range(0, int(total_duration - clip_duration), step):
        end_sec = start_sec + clip_duration
        audio_score = float(np.mean(rms_norm[start_sec:end_sec]))
        neural_score = (
            float(np.mean(neural_scores[start_sec:end_sec]))
            if neural_scores is not None
            else audio_score
        )
        reg_score = (
            float(np.mean(reg_scores[start_sec:end_sec]))
            if reg_scores is not None
            else audio_score
        )

        window_texts = [
            seg["text"].strip()
            for seg in whisper_segments
            if seg["end"] >= start_sec and seg["start"] <= end_sec
        ]
        combined_text = " ".join(window_texts)
        words = set(re.findall(r"[a-z0-9]+", combined_text.lower()))
        matched = sorted(words.intersection(active_keywords))
        text_score = min(len(matched) * 0.25, 1.0)

        if neural_scores is not None and reg_scores is not None:
            final_score = round((0.40 * neural_score) + (0.25 * reg_score) + (0.20 * audio_score) + (0.15 * text_score), 3)
        elif neural_scores is not None:
            final_score = round((0.55 * neural_score) + (0.25 * audio_score) + (0.20 * text_score), 3)
        else:
            final_score = round((0.6 * audio_score) + (0.4 * text_score), 3)

        candidates.append({
            "start": float(start_sec),
            "end": float(end_sec),
            "neural_score": round(neural_score, 3),
            "regressor_score": round(reg_score, 3),
            "audio_score": round(audio_score, 3),
            "text_score": round(text_score, 3),
            "score": final_score,
            "matched_keywords": matched,
            "selected": False,
            "text": combined_text[:200],
        })

    candidates.sort(key=lambda x: x["score"], reverse=True)
    selected = []
    for cand in candidates:
        if all(abs(cand["start"] - s["start"]) >= clip_duration for s in selected):
            cand["selected"] = True
            selected.append({
                "start": cand["start"],
                "end": cand["end"],
                "score": cand["score"],
                "text": cand["text"],
            })
        if len(selected) == top_k:
            break

    selected.sort(key=lambda x: x["start"])
    score_elapsed = round(time.perf_counter() - t_score_start, 3)

    if telemetry_out is not None:
        telemetry_out.update({
            "model_used": model_used,
            "regressor_used": regressor_used,
            "audio_duration_sec": round(float(total_duration), 2),
            "rms_timeline": rms_timeline,
            "energy_spikes": sorted(energy_spikes, key=lambda x: x["sec"]),
            "whisper_segments": whisper_segments,
            "candidates": sorted(candidates, key=lambda c: c["start"]),
            "timings_sub": {
                "librosa_rms_sec": rms_elapsed,
                "whisper_transcribe_sec": whisper_elapsed,
                "scoring_fusion_sec": score_elapsed,
            },
        })

    return selected


def reframe_vertical_opencv(
    video_path: str,
    start_sec: float,
    end_sec: float,
    output_path: str,
    stats_out: dict | None = None,
) -> None:
    """Crop video to 9:16 vertical format tracking speaker face via Haar Cascade and mux audio."""
    t_reframe_start = time.perf_counter()
    temp_silent = output_path.replace(".mp4", "_silent.mp4")
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    target_w = min(orig_w, int(orig_h * (9 / 16)))
    if target_w % 2 != 0:
        target_w -= 1  # H.264 requires even dimensions

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    start_frame = int(start_sec * fps)
    end_frame = int(end_sec * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(temp_silent, fourcc, fps, (target_w, orig_h))

    center_x = orig_w // 2
    frame_idx = start_frame
    frames_processed = 0
    detections_run = 0
    faces_found = 0

    while cap.isOpened() and frame_idx < end_frame:
        ret, frame = cap.read()
        if not ret:
            break

        if (frame_idx - start_frame) % 10 == 0:
            detections_run += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(50, 50))
            if len(faces) > 0:
                faces_found += 1
                x, _, w, _ = max(faces, key=lambda f: f[2] * f[3])
                detected_cx = x + w // 2
                center_x = int(0.7 * center_x + 0.3 * detected_cx)

        x1 = max(0, min(center_x - target_w // 2, orig_w - target_w))
        cropped = frame[:, x1:x1 + target_w]
        out.write(cropped)
        frame_idx += 1
        frames_processed += 1

    cap.release()
    out.release()
    opencv_elapsed = round(time.perf_counter() - t_reframe_start, 3)

    t_mux_start = time.perf_counter()
    duration = end_sec - start_sec
    mux_cmd = [
        "ffmpeg", "-y",
        "-i", temp_silent,
        "-ss", str(start_sec), "-t", str(duration), "-i", video_path,
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-map", "0:v:0", "-map", "1:a:0",
        "-shortest", output_path,
    ]
    subprocess.run(mux_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    mux_elapsed = round(time.perf_counter() - t_mux_start, 3)
    if os.path.exists(temp_silent):
        os.remove(temp_silent)

    if stats_out is not None:
        stats_out.update({
            "clip": os.path.basename(output_path),
            "frames_processed": frames_processed,
            "detections_run": detections_run,
            "faces_found": faces_found,
            "hit_rate_pct": round((faces_found / max(detections_run, 1)) * 100, 1),
            "opencv_sec": opencv_elapsed,
            "ffmpeg_mux_sec": mux_elapsed,
        })


def run_extraction_pipeline(
    video_path: str,
    job_id: int,
    output_dir: str = CLIPS_DIR,
    clip_duration: int = 15,
    top_k: int = 3,
    custom_keywords: str | None = None,
    progress_callback=None,
    telemetry_out: dict | None = None,
    self_train_capture: dict | None = None,
) -> list[dict]:
    """Run the end-to-end highlight extraction and vertical reframing pipeline for a job."""
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    t_total_start = time.perf_counter()
    audio_path = os.path.join(UPLOAD_DIR, f"job_{job_id}_audio.wav")

    cap_meta = cv2.VideoCapture(video_path)
    fps_meta = round(float(cap_meta.get(cv2.CAP_PROP_FPS) or 0.0), 2)
    width_meta = int(cap_meta.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height_meta = int(cap_meta.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    frame_count_meta = int(cap_meta.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap_meta.release()
    file_size_mb = round(os.path.getsize(video_path) / (1024 * 1024), 2) if os.path.exists(video_path) else 0.0

    if progress_callback:
        progress_callback("EXTRACTING_AUDIO", 15, "Extracting 16kHz mono audio track via FFmpeg...")
    t_audio_start = time.perf_counter()
    extract_audio(video_path, audio_path)
    audio_extract_sec = round(time.perf_counter() - t_audio_start, 3)

    parsed_keywords = set(re.findall(r"[a-z0-9]+", (custom_keywords or "").lower()))
    hl_telemetry: dict = {}
    highlights = compute_multimodal_highlights(
        video_path,
        audio_path,
        clip_duration=clip_duration,
        top_k=top_k,
        custom_keywords=parsed_keywords,
        progress_callback=progress_callback,
        telemetry_out=hl_telemetry,
        self_train_capture=self_train_capture,
    )

    generated_clips = []
    face_tracking_clips = []
    total_hl = max(len(highlights), 1)
    opencv_total_sec = 0.0
    mux_total_sec = 0.0

    for idx, hl in enumerate(highlights, start=1):
        if progress_callback:
            pct = 65 + int((idx - 1) / total_hl * 30)
            progress_callback(
                "REFRAMING_OPENCV",
                pct,
                f"Auto-reframing clip {idx} of {total_hl} to 9:16 with OpenCV face tracking...",
            )
        clip_filename = f"job_{job_id}_clip_{idx}.mp4"
        clip_path = os.path.join(output_dir, clip_filename)
        clip_stats: dict = {}
        reframe_vertical_opencv(video_path, hl["start"], hl["end"], clip_path, stats_out=clip_stats)
        face_tracking_clips.append(clip_stats)
        opencv_total_sec += clip_stats.get("opencv_sec", 0.0)
        mux_total_sec += clip_stats.get("ffmpeg_mux_sec", 0.0)

        generated_clips.append({
            "clip_path": clip_path,
            "start_sec": hl["start"],
            "end_sec": hl["end"],
            "highlight_score": hl["score"],
            "transcript_snippet": hl["text"],
        })

    if os.path.exists(audio_path):
        os.remove(audio_path)

    total_sec = round(time.perf_counter() - t_total_start, 3)
    if telemetry_out is not None:
        sub_t = hl_telemetry.pop("timings_sub", {})
        telemetry_out.update({
            "model_used": hl_telemetry.get("model_used", "HeuristicFusion"),
            "regressor_used": hl_telemetry.get("regressor_used", "None"),
            "video_meta": {
                "duration_sec": hl_telemetry.get("audio_duration_sec") or round(frame_count_meta / max(fps_meta, 1.0), 2),
                "fps": fps_meta,
                "width": width_meta,
                "height": height_meta,
                "file_size_mb": file_size_mb,
                "clip_duration_setting": clip_duration,
                "top_k_setting": top_k,
                "custom_keywords": sorted(parsed_keywords),
            },
            "timings_sec": {
                "audio_extract": audio_extract_sec,
                "librosa_rms": sub_t.get("librosa_rms_sec", 0.0),
                "whisper_transcribe": sub_t.get("whisper_transcribe_sec", 0.0),
                "scoring_fusion": sub_t.get("scoring_fusion_sec", 0.0),
                "opencv_reframe": round(opencv_total_sec, 3),
                "ffmpeg_mux": round(mux_total_sec, 3),
                "total": total_sec,
            },
            "rms_timeline": hl_telemetry.get("rms_timeline", []),
            "energy_spikes": hl_telemetry.get("energy_spikes", []),
            "candidates": hl_telemetry.get("candidates", []),
            "whisper_segments": hl_telemetry.get("whisper_segments", []),
            "face_tracking": face_tracking_clips,
        })

    return generated_clips
