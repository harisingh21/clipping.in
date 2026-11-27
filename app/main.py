"""FastAPI application factory wiring routers, database tables, and static mounts."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import (
    APP_TITLE,
    APP_VERSION,
    CLIPS_DIR,
    INVOICES_DIR,
    STATIC_DIR,
    ensure_ffmpeg_on_path,
    ensure_runtime_dirs,
)
from app.database import Base, engine
import app.models  # noqa: F401  Ensure ORM models are registered on Base.metadata
from app.routers import admin, client

ensure_ffmpeg_on_path()
ensure_runtime_dirs()
Base.metadata.create_all(bind=engine)

app = FastAPI(title=APP_TITLE, version=APP_VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(client.router)
app.include_router(admin.router)

# Mount static directories after API routes so /clips/{id}/publish and /invoices/generate match first
app.mount("/clips", StaticFiles(directory=CLIPS_DIR), name="clips")
app.mount("/invoices", StaticFiles(directory=INVOICES_DIR), name="invoices")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
