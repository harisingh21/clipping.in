"""Experience-replay continual self-training engine for MRHiSumHighlightNet."""

from datetime import datetime, timezone
import json
import os
import threading

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from app.ml.model import FEATURE_NAMES, MRHiSumHighlightNet
from app.ml.train_mrhisum import compute_mrhisum_map

CHECKPOINT_PATH = os.path.join("app", "ml", "mrhisum_highlight_net.pt")
REPORT_PATH = os.path.join("app", "ml", "training_report.json")
HISTORY_PATH = os.path.join("app", "ml", "self_training_history.json")
REGRESSOR_PKL_PATH = os.path.join("app", "ml", "highlight_regressor.pkl")
REGRESSOR_REPORT_PATH = os.path.join("app", "ml", "regressor_report.json")
MRHISUM_CACHE_PATH = os.path.join("data", "mrhisum_features_cache.npz")
SELF_TRAIN_DIR = os.path.join("data", "self_train")

_TRAIN_LOCK = threading.Lock()


def _sample_path(job_id: int) -> str:
    return os.path.join(SELF_TRAIN_DIR, f"job_{job_id}.npz")


def _meta_path(job_id: int) -> str:
    return os.path.join(SELF_TRAIN_DIR, f"job_{job_id}.json")


def save_upload_sample(
    job_id: int,
    filename: str,
    features: np.ndarray,
    pseudo_targets: np.ndarray,
) -> None:
    """Persist an uploaded video's (T, 10) features and pseudo-labels for continual replay."""
    if len(features) < 2:
        return
    os.makedirs(SELF_TRAIN_DIR, exist_ok=True)
    weights = np.full(len(features), 0.7, dtype=np.float32)
    np.savez_compressed(
        _sample_path(job_id),
        X=features.astype(np.float32),
        y=np.clip(pseudo_targets, 0.0, 1.0).astype(np.float32),
        w=weights,
    )
    with open(_meta_path(job_id), "w", encoding="utf-8") as f:
        json.dump(
            {
                "job_id": job_id,
                "filename": filename,
                "frames": int(len(features)),
                "published_clips": 0,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            },
            f,
            indent=2,
        )


def update_publish_feedback(job_id: int, clips: list) -> bool:
    """Update a job's replay targets using creator publish choices (published=0.92, unpublished=0.30)."""
    sp = _sample_path(job_id)
    if not os.path.exists(sp):
        return False

    data = np.load(sp, allow_pickle=False)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.float32)
    w = data["w"].astype(np.float32)

    pub_count = 0
    for clip in clips:
        s0 = max(0, int(clip.start_sec))
        s1 = min(len(y), max(s0 + 1, int(np.ceil(clip.end_sec))))
        if clip.is_published:
            y[s0:s1] = 0.92
            w[s0:s1] = 2.0
            pub_count += 1
        else:
            # Soft negative for unselected candidate windows once creator starts publishing
            y[s0:s1] = np.minimum(y[s0:s1], 0.35)
            w[s0:s1] = np.maximum(w[s0:s1], 1.1)

    np.savez_compressed(sp, X=X, y=y, w=w)
    mp = _meta_path(job_id)
    meta = {"job_id": job_id, "frames": int(len(X))}
    if os.path.exists(mp):
        with open(mp, encoding="utf-8") as f:
            meta = json.load(f)
    meta["published_clips"] = pub_count
    meta["updated_at"] = datetime.now(timezone.utc).isoformat()
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return True


def _load_mrhisum_split() -> tuple[list[dict], list[dict]]:
    if not os.path.exists(MRHISUM_CACHE_PATH):
        return [], []
    loaded = np.load(MRHISUM_CACHE_PATH, allow_pickle=False)
    manifest_path = os.path.join("data", "mrhisum_manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            vids = [m["video_id"] for m in json.load(f) if f"{m['video_id']}_X" in loaded.files]
    else:
        vids = sorted({k[:-2] for k in loaded.files if k.endswith("_X")})
    samples = [{"video_id": v, "X": loaded[f"{v}_X"], "y": loaded[f"{v}_y"]} for v in vids]

    rng = np.random.RandomState(42)
    perm = rng.permutation(len(samples))
    n_val = max(6, int(round(len(samples) * 0.2))) if len(samples) >= 10 else max(1, len(samples) // 5)
    val_idx = set(perm[:n_val].tolist())
    train_s = [s for i, s in enumerate(samples) if i not in val_idx]
    val_s = [s for i, s in enumerate(samples) if i in val_idx]
    return train_s, val_s


def _load_self_train_samples() -> tuple[list[dict], int, int]:
    if not os.path.isdir(SELF_TRAIN_DIR):
        return [], 0, 0
    samples = []
    pub_clips = 0
    for name in sorted(os.listdir(SELF_TRAIN_DIR)):
        if not name.endswith(".npz"):
            continue
        sp = os.path.join(SELF_TRAIN_DIR, name)
        loaded = np.load(sp, allow_pickle=False)
        samples.append({
            "X": loaded["X"].astype(np.float32),
            "y": loaded["y"].astype(np.float32),
            "w": loaded["w"].astype(np.float32),
        })
        mp = sp[:-4] + ".json"
        if os.path.exists(mp):
            with open(mp, encoding="utf-8") as f:
                pub_clips += int(json.load(f).get("published_clips", 0))
    return samples, len(samples), pub_clips


def _eval_validation(model: MRHiSumHighlightNet, val_samples: list[dict]) -> dict:
    if not val_samples:
        return {"val_mse": 0.0, "val_mae": 0.0, "val_pearson_r": 0.0, "val_map50": 0.0, "val_map15": 0.0}
    model.eval()
    criterion = nn.MSELoss()
    mses, maes, pearsons, map50s, map15s = [], [], [], [], []
    with torch.no_grad():
        for vs in val_samples:
            vx = torch.tensor(vs["X"], dtype=torch.float32)
            vy = torch.tensor(vs["y"], dtype=torch.float32)
            vp = model(vx)
            mses.append(float(criterion(vp, vy).item()))
            vp_np = vp.numpy()
            gt_np = vs["y"]
            maes.append(float(np.mean(np.abs(vp_np - gt_np))))
            if np.std(vp_np) > 1e-6 and np.std(gt_np) > 1e-6:
                pearsons.append(float(np.corrcoef(vp_np, gt_np)[0, 1]))
            ap50, ap15 = compute_mrhisum_map(gt_np, vp_np)
            map50s.append(ap50)
            map15s.append(ap15)

    return {
        "best_val_mse": round(float(np.mean(mses)), 5),
        "val_mae": round(float(np.mean(maes)), 4),
        "val_pearson_r": round(float(np.mean(pearsons)) if pearsons else 0.0, 4),
        "val_map50": round(float(np.mean(map50s)), 4),
        "val_map15": round(float(np.mean(map15s)), 4),
    }


def run_self_training_round(trigger: str, job_id: int | None = None, epochs: int = 8) -> dict:
    """
    Fine-tune MRHiSumHighlightNet using experience replay (MR.HiSum base + uploaded user videos
    and publish feedback), gated by validation MSE regression checks.
    """
    with _TRAIN_LOCK:
        if not os.path.exists(CHECKPOINT_PATH):
            return {"status": "SKIPPED", "reason": "Base checkpoint missing."}

        user_samples, user_video_count, pub_clip_count = _load_self_train_samples()
        if not user_samples:
            return {"status": "SKIPPED", "reason": "No user upload samples available yet."}

        mrhisum_train, mrhisum_val = _load_mrhisum_split()

        ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
        hidden_dims = tuple(ckpt.get("hidden_dims", (64, 32)))
        model = MRHiSumHighlightNet(in_dim=len(FEATURE_NAMES), hidden_dims=hidden_dims)
        model.load_state_dict(ckpt["model_state_dict"])

        baseline_metrics = _eval_validation(model, mrhisum_val)
        baseline_mse = baseline_metrics.get("best_val_mse", 1.0)

        # Build combined Experience Replay tensors
        X_parts = [s["X"] for s in user_samples]
        y_parts = [s["y"] for s in user_samples]
        w_parts = [s["w"] for s in user_samples]

        for ms in mrhisum_train:
            X_parts.append(ms["X"].astype(np.float32))
            y_parts.append(ms["y"].astype(np.float32))
            w_parts.append(np.ones(len(ms["y"]), dtype=np.float32))

        X_all = torch.tensor(np.concatenate(X_parts, axis=0), dtype=torch.float32)
        y_all = torch.tensor(np.concatenate(y_parts, axis=0), dtype=torch.float32)
        w_all = torch.tensor(np.concatenate(w_parts, axis=0), dtype=torch.float32)

        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-2)
        batch_size = 256
        torch.manual_seed(int(datetime.now(timezone.utc).timestamp()) % 10000)

        best_round_mse = float("inf")
        best_round_state = None
        best_round_metrics = baseline_metrics

        for _ in range(epochs):
            model.train()
            perm = torch.randperm(X_all.shape[0])
            for start in range(0, X_all.shape[0], batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad()
                preds = model(X_all[idx])
                loss = (w_all[idx] * (preds - y_all[idx]) ** 2).mean()
                loss.backward()
                optimizer.step()

            ep_metrics = _eval_validation(model, mrhisum_val)
            ep_mse = ep_metrics.get("best_val_mse", 1.0)
            if ep_mse < best_round_mse:
                best_round_mse = ep_mse
                best_round_metrics = ep_metrics
                best_round_state = {k: v.clone() for k, v in model.state_dict().items()}

        if best_round_state is not None:
            model.load_state_dict(best_round_state)

        new_metrics = best_round_metrics
        new_mse = new_metrics.get("best_val_mse", 1.0)

        # Safety regression gate: keep checkpoint only if validation MSE doesn't degrade
        accepted = (not mrhisum_val) or (new_mse <= baseline_mse + 0.004)
        prev_version = int(ckpt.get("model_version", 1))
        new_version = prev_version + 1 if accepted else prev_version

        if accepted:
            ckpt["model_state_dict"] = model.state_dict()
            ckpt["model_version"] = new_version
            ckpt["self_trained_videos"] = user_video_count
            ckpt["published_feedback_clips"] = pub_clip_count
            torch.save(ckpt, CHECKPOINT_PATH)

            if os.path.exists(REPORT_PATH):
                with open(REPORT_PATH, encoding="utf-8") as f:
                    report = json.load(f)
            else:
                report = {"model_name": "MRHiSumHighlightNet", "videos": []}

            report["model_version"] = new_version
            report["self_trained_videos"] = user_video_count
            report["published_feedback_clips"] = pub_clip_count
            report["last_self_trained_at"] = datetime.now(timezone.utc).isoformat()
            report["metrics"] = new_metrics
            with open(REPORT_PATH, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)

            if os.path.exists(REGRESSOR_PKL_PATH) and mrhisum_val:
                bundle = joblib.load(REGRESSOR_PKL_PATH)
                reg = bundle.get("model")
                if reg is not None:
                    reg.fit(X_all.numpy(), y_all.numpy(), sample_weight=w_all.numpy())
                    X_val_np = np.concatenate([s["X"] for s in mrhisum_val], axis=0)
                    y_val_np = np.concatenate([s["y"] for s in mrhisum_val], axis=0)
                    y_pred_np = np.clip(reg.predict(X_val_np), 0.0, 1.0)
                    reg_mse = float(mean_squared_error(y_val_np, y_pred_np))
                    joblib.dump(bundle, REGRESSOR_PKL_PATH)
                    if os.path.exists(REGRESSOR_REPORT_PATH):
                        with open(REGRESSOR_REPORT_PATH, encoding="utf-8") as rf:
                            reg_rep = json.load(rf)
                        reg_rep["val_metrics"] = {
                            "mse": round(reg_mse, 5),
                            "rmse": round(float(np.sqrt(reg_mse)), 5),
                            "mae": round(float(mean_absolute_error(y_val_np, y_pred_np)), 5),
                            "r2_score": round(float(r2_score(y_val_np, y_pred_np)), 5),
                        }
                        reg_rep["self_trained_videos"] = user_video_count
                        with open(REGRESSOR_REPORT_PATH, "w", encoding="utf-8") as rf:
                            json.dump(reg_rep, rf, indent=2)

        history = []
        if os.path.exists(HISTORY_PATH):
            try:
                with open(HISTORY_PATH, encoding="utf-8") as f:
                    history = json.load(f)
            except Exception:
                history = []

        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "trigger": trigger,
            "job_id": job_id,
            "accepted": accepted,
            "model_version": new_version,
            "user_videos_in_buffer": user_video_count,
            "published_feedback_clips": pub_clip_count,
            "baseline_val_mse": baseline_mse,
            "new_val_mse": new_mse,
            "val_map50": new_metrics.get("val_map50", 0.0),
        }
        history.insert(0, entry)
        history = history[:30]
        with open(HISTORY_PATH, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        return {"status": "UPDATED" if accepted else "REJECTED_BY_VAL_GATE", **entry}
