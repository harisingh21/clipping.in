"""SQLAlchemy ORM models for jobs, highlight clips, invoices, and telemetry."""

from datetime import datetime
from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from app.database import Base


class VideoJob(Base):
    __tablename__ = "video_jobs"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, nullable=False)
    filepath = Column(String, nullable=False)
    status = Column(String, default="PROCESSING")
    created_at = Column(DateTime, default=datetime.utcnow)

    clips = relationship("HighlightClip", back_populates="job")
    telemetry = relationship("JobTelemetry", back_populates="job", uselist=False)


class HighlightClip(Base):
    __tablename__ = "highlight_clips"

    id = Column(Integer, primary_key=True, index=True)
    job_id = Column(Integer, ForeignKey("video_jobs.id"))
    clip_path = Column(String, nullable=False)
    start_sec = Column(Float, nullable=False)
    end_sec = Column(Float, nullable=False)
    highlight_score = Column(Float, default=0.0)
    transcript_snippet = Column(String, default="")
    is_published = Column(Boolean, default=False)
    published_at = Column(DateTime, nullable=True)

    job = relationship("VideoJob", back_populates="clips")


class Invoice(Base):
    __tablename__ = "invoices"

    id = Column(Integer, primary_key=True, index=True)
    invoice_number = Column(String, unique=True, index=True)
    published_clip_count = Column(Integer, nullable=False)
    rate_per_clip = Column(Float, default=15.0)
    total_amount = Column(Float, nullable=False)
    pdf_path = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class JobTelemetry(Base):
    __tablename__ = "job_telemetry"

    id = Column(Integer, primary_key=True, index=True)
    job_id = Column(Integer, ForeignKey("video_jobs.id"), unique=True, index=True)
    telemetry_json = Column(Text, nullable=False, default="{}")
    updated_at = Column(DateTime, default=datetime.utcnow)

    job = relationship("VideoJob", back_populates="telemetry")


class ContactMessage(Base):
    __tablename__ = "contact_messages"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False)
    email = Column(String, nullable=False)
    subject = Column(String, nullable=False)
    message = Column(Text, nullable=False)
    status = Column(String, default="OPEN")
    created_at = Column(DateTime, default=datetime.utcnow)


class SocialShare(Base):
    __tablename__ = "social_shares"

    id = Column(Integer, primary_key=True, index=True)
    clip_id = Column(Integer, ForeignKey("highlight_clips.id"), index=True)
    platform = Column(String, nullable=False)
    caption = Column(Text, default="")
    shared_at = Column(DateTime, default=datetime.utcnow)
