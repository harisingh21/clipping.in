"""Shared 10-feature multimodal extractor (Librosa + OpenCV + Whisper) for training & inference."""

import re
import cv2
import librosa
import numpy as np

from app.config import HOOK_KEYWORDS


def _safe_norm(arr: np.ndarray) -> np.ndarray:
    if len(arr) == 0:
        return arr
    mn = float(np.min(arr))
    mx = float(np.max(arr))
    return (arr - mn) / (mx - mn + 1e-6)


def extract_visual_1fps_features(video_path: str, n_seconds: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample 1 frame per second to extract normalized motion and face-presence signals."""
    motion = np.zeros(n_seconds, dtype=np.float32)
    face_pres = np.zeros(n_seconds, dtype=np.float32)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return motion, face_pres

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    prev_gray = None

    for sec in range(n_seconds):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * fps))
        ret, frame = cap.read()
        if not ret:
            break
        small = cv2.resize(frame, (160, 90))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if prev_gray is not None:
            diff = np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))
            motion[sec] = float(np.mean(diff))
        prev_gray = gray

        faces = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=4, minSize=(18, 18))
        face_pres[sec] = 1.0 if len(faces) > 0 else 0.0

    cap.release()
    return _safe_norm(motion).astype(np.float32), face_pres


def extract_multimodal_features(
    video_path: str,
    audio_path: str,
    whisper_segments: list[dict],
    custom_keywords: set[str] | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Extract an aligned (T, 10) multimodal feature matrix at 1-second resolution
    plus raw acoustic telemetry vectors.
    """
    active_keywords = HOOK_KEYWORDS | (custom_keywords or set())
    y, sr = librosa.load(audio_path, sr=16000)
    total_duration = float(librosa.get_duration(y=y, sr=sr))
    hop = sr  # 1-second hop

    rms = librosa.feature.rms(y=y, frame_length=sr, hop_length=hop)[0]
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop)[0]
    zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=sr, hop_length=hop)[0]

    n_sec = max(1, min(len(rms), len(onset), len(centroid), len(zcr)))
    rms_norm = _safe_norm(rms[:n_sec]).astype(np.float32)
    onset_norm = _safe_norm(onset[:n_sec]).astype(np.float32)
    centroid_norm = _safe_norm(centroid[:n_sec]).astype(np.float32)
    zcr_norm = _safe_norm(zcr[:n_sec]).astype(np.float32)

    rms_delta = np.zeros(n_sec, dtype=np.float32)
    if n_sec > 1:
        rms_delta[1:] = np.abs(np.diff(rms_norm))
        rms_delta = _safe_norm(rms_delta).astype(np.float32)

    rms_local_contrast = np.zeros(n_sec, dtype=np.float32)
    for t in range(n_sec):
        lo = max(0, t - 7)
        hi = min(n_sec, t + 8)
        rms_local_contrast[t] = max(0.0, float(rms_norm[t] - np.mean(rms_norm[lo:hi])))
    rms_local_contrast = _safe_norm(rms_local_contrast).astype(np.float32)

    motion_norm, face_pres = extract_visual_1fps_features(video_path, n_sec)

    speech_density = np.zeros(n_sec, dtype=np.float32)
    hook_density = np.zeros(n_sec, dtype=np.float32)
    for t in range(n_sec):
        w_start, w_end = float(t), float(t + 1)
        overlap = 0.0
        for seg in whisper_segments:
            s0 = float(seg.get("start", 0.0))
            s1 = float(seg.get("end", 0.0))
            inter = max(0.0, min(w_end, s1) - max(w_start, s0))
            overlap += inter
        speech_density[t] = min(1.0, overlap)

        win_text = " ".join(
            seg.get("text", "")
            for seg in whisper_segments
            if float(seg.get("end", 0.0)) >= max(0.0, t - 2.0) and float(seg.get("start", 0.0)) <= t + 5.0
        )
        words = set(re.findall(r"[a-z0-9]+", win_text.lower()))
        hook_density[t] = min(1.0, len(words.intersection(active_keywords)) * 0.25)

    features = np.stack(
        [
            rms_norm,
            rms_delta,
            rms_local_contrast,
            onset_norm,
            centroid_norm,
            zcr_norm,
            motion_norm,
            face_pres,
            speech_density,
            hook_density,
        ],
        axis=1,
    ).astype(np.float32)

    meta = {
        "total_duration": total_duration,
        "n_sec": n_sec,
        "rms_norm": rms_norm,
    }
    return features, meta
