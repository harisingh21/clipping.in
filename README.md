<p align="center">
  <img src="static/clipping-logo-3d.svg" alt="clipping.in 3D logo" width="300" />
</p>

<p align="center">
  <a href="https://codespaces.new/harisingh21/clipping.in">
    <img src="https://github.com/codespaces/badge.svg" alt="Open in GitHub Codespaces" />
  </a>
  <a href="https://render.com/deploy?repo=https://github.com/harisingh21/clipping.in">
    <img src="https://render.com/images/deploy-to-render-button.svg" alt="Deploy to Render" />
  </a>
</p>

# clipping.in — 3D Automated Video Highlight Extraction & Dynamic Pay-Per-Publish System

An interconnected **two-UI + FastAPI backend** platform with an **ultra-3D Non-Linear Video Editing (NLE)** interface that extracts peak `9:16` vertical Shorts from long-form videos using multimodal AI (**PyTorch MRHiSumHighlightNet + scikit-learn RidgeRegression (.pkl) + Librosa RMS + OpenAI Whisper + OpenCV face tracking + FFmpeg**), self-trains continuously on uploads and creator publish feedback, and generates automated **ReportLab A4 PDF invoices** at `Rs. 15.00 INR` per published clip.

---

## One-Click Access & Launch Options

### 1. One-Click Run Locally (Windows)
Double-click **`launch_clipping.bat`** in the project root (or run it from terminal). It automatically creates `.venv`, installs dependencies, starts FastAPI on port `8000`, and opens **`http://127.0.0.1:8000`** in your browser.

On **macOS / Linux**:
```bash
chmod +x launch_clipping.sh && ./launch_clipping.sh
```

### 2. One-Click Open in Browser (GitHub Codespaces)
Click **Open in GitHub Codespaces** above (or visit **`https://codespaces.new/harisingh21/clipping.in`**). Codespaces uses `.devcontainer/devcontainer.json` to automatically install `ffmpeg` and `requirements.txt`, run `uvicorn main:app --host 0.0.0.0 --port 8000`, and open the live app preview in your browser.

### 3. One-Click Cloud Deploy (Render / Docker)
- **Render Blueprint (`render.yaml`):** Click the **Deploy to Render** button above (`https://render.com/deploy?repo=https://github.com/harisingh21/clipping.in`) — `render.yaml` + `Dockerfile` automatically configure FFmpeg, Python dependencies, port `8000`, and default env vars.
- **Docker:**
```bash
docker build -t clipping-in .
docker run -p 8000:8000 clipping-in
```

---

## Live URLs & Demo Access
- **Client 3D Timeline Studio:** `http://127.0.0.1:8000/` (Upload, Steering Prompt, Clips, `AI Data` Inspector, Social Share Modal, Billing & PDF, `AI Model & Data`, `Contact & Social`)
- **Admin Editing Ops, Telemetry & Backups Console:** `http://127.0.0.1:8000/admin`
  - Default Admin Key: `clipping-admin-2026` (override via `CLIPPING_ADMIN_KEY`)
- **Swagger / OpenAPI Docs:** `http://127.0.0.1:8000/docs`

---

## Repository Structure

```text
clipping.in/
├── main.py                         # Uvicorn ASGI entrypoint (`uvicorn main:app --reload`)
├── launch_clipping.bat             # Windows 1-click setup + launch + auto-open browser
├── launch_clipping.sh              # Linux/macOS 1-click setup + launch
├── Dockerfile                      # Production container with FFmpeg + OpenCV libs
├── render.yaml                     # Render 1-click cloud deploy Blueprint
├── .devcontainer/
│   └── devcontainer.json           # GitHub Codespaces 1-click browser workspace
├── requirements.txt                # Pinned Python dependencies
├── .gitignore
├── app/
│   ├── config.py                   # Settings, directories, FFmpeg PATH helper
│   ├── database.py                 # SQLAlchemy engine, SessionLocal, Base, get_db
│   ├── models.py                   # VideoJob, HighlightClip, Invoice, JobTelemetry, ContactMessage, SocialShare
│   ├── main.py                     # FastAPI app factory, CORS, routers & static mounts
│   ├── ml/
│   │   ├── model.py                # 10 multimodal features & PyTorch MRHiSumHighlightNet (1D-CNN + BiGRU)
│   │   ├── train_mrhisum.py        # Training script on MR.HiSum ground-truth videos
│   │   ├── train_regressor.py      # scikit-learn regressor benchmark & .pkl exporter
│   │   ├── online_trainer.py       # Continual experience-replay self-training with val MSE gate
│   │   ├── mrhisum_highlight_net.pt
│   │   ├── highlight_regressor.pkl
│   │   ├── training_report.json
│   │   └── regressor_report.json
│   ├── routers/
│   │   ├── client.py               # Studio routes (`/upload`, `/jobs`, `/clips/...`, `/billing`, `/system/info`, `/contact`)
│   │   └── admin.py                # Protected Ops routes (`/admin`, `/api/admin/backups/*`, `/api/admin/contacts/*`, `/api/admin/export/*`)
│   └── services/
│       ├── video_processor.py      # FFmpeg, Librosa, Whisper, PyTorch/Ridge fusion, OpenCV 9:16 crop
│       ├── invoice_generator.py    # ReportLab A4 INR PDF generator
│       ├── backup_service.py       # SQLite backup snapshot + ML reports ZIP builder
│       └── state.py                # Serialization, billing state, ML report loader, job cleanup
├── static/
│   ├── clipping-icon-3d.svg        # 3D square clapperboard emblem & favicon
│   ├── clipping-logo-3d.svg        # 3D extruded clipping.in wordmark lockup
│   ├── index.html                  # Ultra-3D Client Timeline Studio UI
│   └── admin.html                  # Ultra-3D Internal Ops, Backups & Telemetry Console
├── scripts/
│   └── download_mrhisum_videos.py  # Downloader for MR.HiSum ground-truth training corpus
└── tests/
    └── test_app.py                 # Unit & pipeline integration tests
```

---

## Original AI & ML Evaluation Metrics
- **Neural Scorer (`MRHiSumHighlightNet`):** Trained on **32 real `MRHiSum` videos** (`3,857` 1s frames; base evaluation `val_map50 = 0.5699`, `val_map15 = 0.2509`, `best_val_mse = 0.07135`) with continual Experience-Replay self-training (`online_trainer.py`).
- **Tabular Regressor (`scikit-learn`):** Benchmarked `LinearRegression`, `RidgeRegression`, and `RandomForestRegressor`; `RidgeRegression` (`highlight_regressor.pkl`) selected (`MSE = 0.07004`, `RMSE = 0.26466`, `MAE = 0.21485`, `R² = -0.00459`).

---

## Re-Training & Tests
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts\download_mrhisum_videos.py
.\.venv\Scripts\python.exe -u app\ml\train_mrhisum.py
.\.venv\Scripts\python.exe app\ml\train_regressor.py
```
