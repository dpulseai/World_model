"""
backend.app.routers.jobs
~~~~~~~~~~~~~~~~~~~~~~~~

REST and WebSocket endpoints for tracking asynchronous pipeline and render jobs:
  - GET /api/v1/jobs/{id}: REST status polling.
  - WS /ws/jobs/{id}: live WebSocket push updates until job reaches terminal state.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect
from sqlalchemy.orm import Session

from backend.app.db import SessionLocal, get_db
from backend.app.models import Job

logger = logging.getLogger(__name__)

router = APIRouter(prefix="", tags=["jobs"])


def _format_job(job: Job) -> dict[str, Any]:
    meta = None
    if job.metadata_json:
        try:
            meta = json.loads(job.metadata_json)
        except Exception:
            meta = None
    return {
        "job_id": job.job_id,
        "project_id": job.project_id,
        "job_type": job.job_type,
        "status": job.status,
        "progress_pct": job.progress_pct,
        "stage_message": job.stage_message,
        "result_uri": job.result_uri,
        "error_message": job.error_message,
        "metadata": meta,
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "updated_at": job.updated_at.isoformat() if job.updated_at else None,
    }


@router.get("/api/v1/jobs/{job_id}")
def get_job_status(job_id: str, db: Session = Depends(get_db)):
    """REST endpoint to poll job state."""
    job = db.query(Job).filter(Job.job_id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return _format_job(job)


@router.websocket("/ws/jobs/{job_id}")
async def websocket_job_updates(websocket: WebSocket, job_id: str):
    """
    WebSocket streaming endpoint. Pushes live status messages to client until
    job reaches 'completed' or 'failed' terminal state.
    """
    await websocket.accept()
    last_status = None
    last_progress = None

    try:
        while True:
            # Query current job state in a separate session
            db = SessionLocal()
            try:
                job = db.query(Job).filter(Job.job_id == job_id).first()
                if not job:
                    await websocket.send_json({"error": f"Job '{job_id}' not found"})
                    await websocket.close(code=1008)
                    return

                data = _format_job(job)
                curr_status = job.status
                curr_progress = job.progress_pct

                # Push when progress or stage changes, or terminal state reached
                if (curr_status != last_status) or (curr_progress != last_progress):
                    await websocket.send_json(data)
                    last_status = curr_status
                    last_progress = curr_progress

                # Terminal state -> exit cleanly
                if curr_status in ("completed", "failed"):
                    # Wait briefly so client processes the message, then close
                    await asyncio.sleep(0.1)
                    await websocket.close(code=1000)
                    return

            finally:
                db.close()

            await asyncio.sleep(0.3)

    except WebSocketDisconnect:
        logger.info(f"Client disconnected from WebSocket for job {job_id}")
    except Exception as e:
        logger.warning(f"WebSocket error for job {job_id}: {e}")
