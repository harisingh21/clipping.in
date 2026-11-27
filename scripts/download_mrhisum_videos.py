"""Download >= 30 short videos from the MR.HiSum dataset using yt-dlp."""

import csv
import json
import os
import subprocess
import sys

import cv2
import h5py

sys.path.insert(0, os.getcwd())
from app.config import ensure_ffmpeg_on_path  # noqa: E402


def main(target_count: int = 32, max_candidates: int = 80) -> None:
    ensure_ffmpeg_on_path()
    out_dir = os.path.join("data", "mrhisum_videos")
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join("data", "mrhisum_manifest.json")

    h5_file = h5py.File(os.path.join("data", "mr_hisum.h5"), "r")
    with open(os.path.join("data", "mrhisum_metadata.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["video_id"] in h5_file]

    rows.sort(key=lambda r: (int(r["duration"]), -int(r["views"])))
    yt_dlp = os.path.join(".venv", "Scripts", "yt-dlp.exe")

    manifest: list[dict] = []
    for row in rows[:max_candidates]:
        if len(manifest) >= target_count:
            break

        vid = row["video_id"]
        yt_id = row["youtube_id"]
        out_path = os.path.join(out_dir, f"{vid}.mp4")

        if not os.path.exists(out_path) or os.path.getsize(out_path) < 10_000:
            url = f"https://www.youtube.com/watch?v={yt_id}"
            cmd = [
                yt_dlp,
                "--no-playlist",
                "--no-warnings",
                "--quiet",
                "-f",
                "worstvideo[ext=mp4]+worstaudio[ext=m4a]/worst[ext=mp4]/worst",
                "--merge-output-format",
                "mp4",
                "-o",
                out_path,
                url,
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if res.returncode != 0 or not os.path.exists(out_path):
                print(f"SKIP {vid} ({yt_id}): download failed")
                continue

        cap = cv2.VideoCapture(out_path)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        cap.release()
        if frames < 100 or fps <= 0:
            print(f"SKIP {vid} ({yt_id}): invalid video stream")
            if os.path.exists(out_path):
                os.remove(out_path)
            continue

        manifest.append({
            "video_id": vid,
            "youtube_id": yt_id,
            "duration_meta": int(row["duration"]),
            "views": int(row["views"]),
            "video_path": out_path,
            "gt_len": int(h5_file[vid]["gtscore"].shape[0]),
        })
        print(f"OK [{len(manifest)}/{target_count}] {vid} ({yt_id}) -> {os.path.getsize(out_path)//1024} KB")

    h5_file.close()
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Downloaded {len(manifest)} valid MR.HiSum videos -> {manifest_path}")
    if len(manifest) < 30:
        raise SystemExit(f"Only downloaded {len(manifest)} videos (< 30 required)")


if __name__ == "__main__":
    main()
