"""Job model + JSON persistence for the Mirage Vision OCR API.

Jobs live in an in-memory dict that is mirrored to ``.jobs.json`` so they
survive process restarts / Render free-tier sleep. Jobs older than
``JOB_TTL_HOURS`` are purged from memory and disk.
"""
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ─── Job Tracking ────────────────────────────────────────────────────────
class JobStatus(str, Enum):
    PENDING = "pending"
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class ItemStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    DONE = "done"
    ERROR = "error"


@dataclass
class JobItem:
    id: str
    filename: str
    status: ItemStatus = ItemStatus.QUEUED
    progress: int = 0
    result: Optional[Dict] = None
    error: Optional[str] = None
    # Token/character metrics (computed from result)
    chars_out: int = 0
    tokens_est: int = 0


@dataclass
class Job:
    id: str
    status: JobStatus = JobStatus.PENDING
    items: List[JobItem] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    total: int = 0
    completed: int = 0
    failed: int = 0
    # Aggregated metrics
    total_chars_out: int = 0
    total_tokens_est: int = 0


# In-memory job store, mirrored to disk so jobs survive restarts/sleep.
jobs: Dict[str, Job] = {}
JOBS_FILE = Path(__file__).parent / ".jobs.json"

# Jobs older than this are purged from memory and disk.
JOB_TTL_HOURS = 48


def _job_to_dict(job: "Job") -> Dict[str, Any]:
    return {
        "id": job.id,
        "status": job.status.value,
        "items": [
            {
                "id": it.id, "filename": it.filename, "status": it.status.value,
                "progress": it.progress, "result": it.result, "error": it.error,
                "chars_out": it.chars_out, "tokens_est": it.tokens_est,
            }
            for it in job.items
        ],
        "created_at": job.created_at.isoformat(),
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "completed_at": job.completed_at.isoformat() if job.completed_at else None,
        "total": job.total, "completed": job.completed, "failed": job.failed,
        "total_chars_out": job.total_chars_out, "total_tokens_est": job.total_tokens_est,
    }


def _compute_metrics(result: Optional[Dict]) -> tuple[int, int]:
    """Return (chars_out, tokens_est) from an OCR result dict.
    Rough heuristic: 4 chars ≈ 1 token for English text."""
    if not result:
        return 0, 0
    # Serialize the whole result to JSON and count chars
    try:
        txt = json.dumps(result, ensure_ascii=False)
    except Exception:
        txt = str(result)
    chars = len(txt)
    tokens = max(1, (chars + 3) // 4)
    return chars, tokens


def _job_from_dict(d: Dict[str, Any]) -> "Job":
    job = Job(
        id=d["id"], status=JobStatus(d["status"]),
        total=d.get("total", 0), completed=d.get("completed", 0), failed=d.get("failed", 0),
        total_chars_out=d.get("total_chars_out", 0), total_tokens_est=d.get("total_tokens_est", 0),
    )
    job.items = [
        JobItem(
            id=it["id"], filename=it["filename"], status=ItemStatus(it["status"]),
            progress=it.get("progress", 0), result=it.get("result"), error=it.get("error"),
            chars_out=it.get("chars_out", 0), tokens_est=it.get("tokens_est", 0),
        )
        for it in d.get("items", [])
    ]
    job.created_at = datetime.fromisoformat(d["created_at"]) if d.get("created_at") else datetime.now()
    job.started_at = datetime.fromisoformat(d["started_at"]) if d.get("started_at") else None
    job.completed_at = datetime.fromisoformat(d["completed_at"]) if d.get("completed_at") else None
    return job


def save_jobs() -> None:
    """Write the full job store to ``.jobs.json``."""
    try:
        JOBS_FILE.write_text(json.dumps({jid: _job_to_dict(j) for jid, j in jobs.items()}), encoding="utf-8")
    except Exception as e:
        logger.error(f"save_jobs failed: {e}")


def purge_old_jobs() -> int:
    """Remove jobs whose created_at is older than JOB_TTL_HOURS. Returns count removed."""
    cutoff = datetime.now() - timedelta(hours=JOB_TTL_HOURS)
    stale = [jid for jid, j in jobs.items() if j.created_at < cutoff]
    for jid in stale:
        jobs.pop(jid, None)
    if stale:
        logger.info(f"Purged {len(stale)} jobs older than {JOB_TTL_HOURS}h")
        save_jobs()
    return len(stale)


def load_jobs() -> None:
    """Load persisted jobs; mark interrupted in-flight jobs as failed."""
    try:
        if not JOBS_FILE.exists():
            return
        data = json.loads(JOBS_FILE.read_text(encoding="utf-8"))
        for jid, d in data.items():
            job = _job_from_dict(d)
            # A process that died mid-job can't resume it; surface as failed.
            if job.status in (JobStatus.PENDING, JobStatus.QUEUED, JobStatus.PROCESSING):
                job.status = JobStatus.FAILED
                for it in job.items:
                    if it.status in (ItemStatus.QUEUED, ItemStatus.PROCESSING):
                        it.status = ItemStatus.ERROR
                        it.error = it.error or "Job interrupted by server restart"
            jobs[jid] = job
        logger.info(f"Loaded {len(jobs)} persisted jobs from {JOBS_FILE}")
        purge_old_jobs()
    except Exception as e:
        logger.error(f"load_jobs failed: {e}")


# Load persisted jobs at import time (covers both `python api.py` and `uvicorn api:app`).
load_jobs()