"""Extract multimodal features on downloaded MR.HiSum videos and train MRHiSumHighlightNet."""

import json
import os
import subprocess
import sys
import tempfile
import time

import h5py
import numpy as np
import torch
import torch.nn as nn
import whisper
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.getcwd())
from app.config import WHISPER_MODEL_NAME, ensure_ffmpeg_on_path  # noqa: E402
from app.ml.features import extract_multimodal_features  # noqa: E402
from app.ml.model import FEATURE_NAMES, MRHiSumHighlightNet  # noqa: E402


def compute_mrhisum_map(gt_scores: np.ndarray, pred_scores: np.ndarray, seg_len: int = 5) -> tuple[float, float]:
    """Compute MAP@50 and MAP@15 highlight detection scores following MR.HiSum's segment evaluation."""
    n = len(gt_scores)
    if n < seg_len * 2:
        return 0.0, 0.0
    gt_segs = np.array([np.mean(gt_scores[i : i + seg_len]) for i in range(0, n - seg_len + 1, seg_len)])
    pred_segs = np.array([np.mean(pred_scores[i : i + seg_len]) for i in range(0, n - seg_len + 1, seg_len)])
    if len(gt_segs) < 3:
        return 0.0, 0.0

    k50 = max(1, int(len(gt_segs) * 0.5))
    k15 = max(1, int(len(gt_segs) * 0.15))

    y_top50 = np.zeros(len(gt_segs), dtype=int)
    y_top50[np.argsort(gt_segs)[-k50:]] = 1
    y_top15 = np.zeros(len(gt_segs), dtype=int)
    y_top15[np.argsort(gt_segs)[-k15:]] = 1

    ap50 = float(average_precision_score(y_top50, pred_segs)) if np.sum(y_top50) > 0 else 0.0
    ap15 = float(average_precision_score(y_top15, pred_segs)) if np.sum(y_top15) > 0 else 0.0
    return ap50, ap15


def build_feature_cache() -> list[dict]:
    ensure_ffmpeg_on_path()
    manifest_path = os.path.join("data", "mrhisum_manifest.json")
    cache_path = os.path.join("data", "mrhisum_features_cache.npz")

    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    if len(manifest) < 30:
        raise RuntimeError(f"Expected >= 30 videos in manifest, found {len(manifest)}")

    h5_file = h5py.File(os.path.join("data", "mr_hisum.h5"), "r")
    whisper_model = whisper.load_model(WHISPER_MODEL_NAME)
    tmp_dir = tempfile.mkdtemp()

    samples: list[dict] = []
    cached = {}
    if os.path.exists(cache_path):
        loaded = np.load(cache_path, allow_pickle=False)
        for k in loaded.files:
            cached[k] = loaded[k]

    for idx, item in enumerate(manifest, start=1):
        vid = item["video_id"]
        x_key = f"{vid}_X"
        y_key = f"{vid}_y"
        if x_key in cached and y_key in cached:
            samples.append({
                "video_id": vid,
                "youtube_id": item["youtube_id"],
                "X": cached[x_key],
                "y": cached[y_key],
            })
            continue

        video_path = item["video_path"]
        audio_path = os.path.join(tmp_dir, f"{vid}.wav")
        subprocess.run(
            ["ffmpeg", "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", audio_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )

        w_res = whisper_model.transcribe(audio_path, fp16=False)
        segments = [
            {"start": float(s.get("start", 0.0)), "end": float(s.get("end", 0.0)), "text": s.get("text", "").strip()}
            for s in w_res.get("segments", [])
        ]
        feats, _ = extract_multimodal_features(video_path, audio_path, segments)
        gt = np.array(h5_file[vid]["gtscore"], dtype=np.float32)

        # Align lengths between extracted 1s audio/video frames and gtscore
        t_len = min(len(feats), len(gt))
        if t_len < 30:
            continue
        feats = feats[:t_len]
        gt = np.clip(gt[:t_len], 0.0, 1.0)

        cached[x_key] = feats
        cached[y_key] = gt
        samples.append({
            "video_id": vid,
            "youtube_id": item["youtube_id"],
            "X": feats,
            "y": gt,
        })
        if os.path.exists(audio_path):
            os.remove(audio_path)
        print(f"EXTRACTED [{idx}/{len(manifest)}] {vid}: shape={feats.shape} gt_mean={gt.mean():.3f}")

    h5_file.close()
    np.savez_compressed(cache_path, **cached)
    for leftover in os.listdir(tmp_dir):
        os.remove(os.path.join(tmp_dir, leftover))
    os.rmdir(tmp_dir)
    return samples


def train() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)

    samples = build_feature_cache()
    if len(samples) < 30:
        raise RuntimeError(f"Need at least 30 valid extracted videos, got {len(samples)}")

    # Video-level 80/20 split so validation evaluates generalization on unseen videos
    perm = np.random.permutation(len(samples))
    n_val = max(6, int(round(len(samples) * 0.2)))
    val_idx = set(perm[:n_val].tolist())
    train_samples = [s for i, s in enumerate(samples) if i not in val_idx]
    val_samples = [s for i, s in enumerate(samples) if i in val_idx]

    X_train = torch.tensor(np.concatenate([s["X"] for s in train_samples], axis=0), dtype=torch.float32)
    y_train = torch.tensor(np.concatenate([s["y"] for s in train_samples], axis=0), dtype=torch.float32)

    model = MRHiSumHighlightNet(in_dim=len(FEATURE_NAMES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=80)
    criterion = nn.MSELoss()

    batch_size = 256
    epoch_history = []
    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, 81):
        model.train()
        idx_perm = torch.randperm(X_train.shape[0])
        train_losses = []
        for start in range(0, X_train.shape[0], batch_size):
            batch_idx = idx_perm[start : start + batch_size]
            xb = X_train[batch_idx]
            yb = y_train[batch_idx]
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))
        scheduler.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for vs in val_samples:
                vx = torch.tensor(vs["X"], dtype=torch.float32)
                vy = torch.tensor(vs["y"], dtype=torch.float32)
                vp = model(vx)
                val_losses.append(float(criterion(vp, vy).item()))

        mean_train = float(np.mean(train_losses))
        mean_val = float(np.mean(val_losses))
        if mean_val < best_val_loss:
            best_val_loss = mean_val
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch in (1, 20, 40, 60, 80):
            epoch_history.append({"epoch": epoch, "train_mse": round(mean_train, 5), "val_mse": round(mean_val, 5)})
            print(f"Epoch {epoch:02d}/80 | train_mse={mean_train:.5f} | val_mse={mean_val:.5f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Final validation evaluation (MAE, Pearson r, MAP@50, MAP@15)
    maes, pearsons, map50s, map15s = [], [], [], []
    with torch.no_grad():
        for vs in val_samples:
            vx = torch.tensor(vs["X"], dtype=torch.float32)
            vp = model(vx).numpy()
            gt = vs["y"]
            maes.append(float(np.mean(np.abs(vp - gt))))
            if np.std(vp) > 1e-6 and np.std(gt) > 1e-6:
                pearsons.append(float(np.corrcoef(vp, gt)[0, 1]))
            ap50, ap15 = compute_mrhisum_map(gt, vp)
            map50s.append(ap50)
            map15s.append(ap15)

    os.makedirs(os.path.join("app", "ml"), exist_ok=True)
    ckpt_path = os.path.join("app", "ml", "mrhisum_highlight_net.pt")
    report_path = os.path.join("app", "ml", "training_report.json")

    torch.save({
        "model_state_dict": model.state_dict(),
        "feature_names": FEATURE_NAMES,
        "hidden_dims": (64, 32),
        "dataset": "MR.HiSum (NeurIPS 2023)",
    }, ckpt_path)

    report = {
        "model_name": "MRHiSumHighlightNet",
        "dataset": "MRHiSum/MR.HiSum (YouTube-8M + Most Replayed gtscore)",
        "total_videos_trained": len(samples),
        "train_video_count": len(train_samples),
        "val_video_count": len(val_samples),
        "total_frames_1s": int(sum(len(s["y"]) for s in samples)),
        "feature_names": FEATURE_NAMES,
        "metrics": {
            "best_val_mse": round(best_val_loss, 5),
            "val_mae": round(float(np.mean(maes)), 4),
            "val_pearson_r": round(float(np.mean(pearsons)) if pearsons else 0.0, 4),
            "val_map50": round(float(np.mean(map50s)), 4),
            "val_map15": round(float(np.mean(map15s)), 4),
        },
        "training_time_sec": round(time.perf_counter() - t0, 2),
        "epoch_history": epoch_history,
        "videos": [
            {"video_id": s["video_id"], "youtube_id": s["youtube_id"], "frames": int(len(s["y"]))}
            for s in samples
        ],
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("TRAINING_COMPLETE:", json.dumps(report["metrics"]))


if __name__ == "__main__":
    train()
