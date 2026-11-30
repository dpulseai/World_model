"""
backend.app.models
~~~~~~~~~~~~~~~~~~

Durable SQLAlchemy ORM models:
  - Project: Master record for an interior design apartment project.
  - Job: Asynchronous orchestration job state (source of truth for progress).
  - UserEditLog: Telemetry audit trail of user moves/swaps in the 3D viewer,
    powering Stage 2 v2 fine-tuning flywheel.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from backend.app.db import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Project(Base):
    """An interior design project created by a customer or design studio."""
    __tablename__ = "projects"

    project_id = Column(String(64), primary_key=True, index=True)
    tenant_id = Column(String(64), index=True, default="default_tenant")
    name = Column(String(256), nullable=False)
    status = Column(String(32), default="created", index=True)  # created, processing, completed, failed
    ceiling_height_m = Column(Float, default=2.8)
    style_prompt = Column(Text, default="Modern interior design")

    # Asset URIs
    video_uri = Column(String(512), nullable=True)
    room_shell_uri = Column(String(512), nullable=True)     # room_shell.glb
    room_shell_json_uri = Column(String(512), nullable=True) # room_shell.json
    scene_graph_json = Column(Text, nullable=True)          # JSON representation of verified SceneGraph
    assembled_glb_uri = Column(String(512), nullable=True)  # assembled_room.glb
    manifest_uri = Column(String(512), nullable=True)       # scene_manifest.json

    created_at = Column(DateTime, default=utcnow)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)

    # Relationships
    jobs = relationship("Job", back_populates="project", cascade="all, delete-orphan")
    edit_logs = relationship("UserEditLog", back_populates="project", cascade="all, delete-orphan")


class Job(Base):
    """
    Asynchronous job state.
    The database row is the durable source of truth for job lifecycle.
    """
    __tablename__ = "jobs"

    job_id = Column(String(64), primary_key=True, index=True)
    project_id = Column(String(64), ForeignKey("projects.project_id"), nullable=False, index=True)
    job_type = Column(String(32), nullable=False, index=True)  # full_pipeline, render, layout, reconstruct
    status = Column(String(32), default="queued", index=True)  # queued, running, completed, failed
    progress_pct = Column(Integer, default=0)                 # 0 to 100
    stage_message = Column(String(256), default="Job queued")
    result_uri = Column(String(512), nullable=True)           # e.g. render image or final glb
    error_message = Column(Text, nullable=True)
    metadata_json = Column(Text, nullable=True)               # Fidelity score, timing, stats

    created_at = Column(DateTime, default=utcnow)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)

    project = relationship("Project", back_populates="jobs")


class UserEditLog(Base):
    """
    Logs every manual furniture move/swap made by users in the 3D viewer.
    Powers the Stage 2 v2 fine-tuning flywheel.
    """
    __tablename__ = "user_edit_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    project_id = Column(String(64), ForeignKey("projects.project_id"), nullable=False, index=True)
    item_id = Column(String(64), nullable=False, index=True)
    old_transform = Column(Text, nullable=False)  # JSON {x, y, z, width, depth, height, yaw_deg}
    new_transform = Column(Text, nullable=False)  # JSON {x, y, z, width, depth, height, yaw_deg}
    timestamp = Column(DateTime, default=utcnow, index=True)

    project = relationship("Project", back_populates="edit_logs")
