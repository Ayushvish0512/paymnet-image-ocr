#!/usr/bin/env python3
"""
FastAPI backend for Mirage Vision OCR.
Endpoints:
- POST /extract - Structured form extraction from single image
- POST /predict - Full OCR + scene understanding from single image
- POST /predict-batch - Batch OCR for multiple images
- POST /jobs - Create a new batch job
- GET /jobs/{job_id} - Get job status
- WS /ws/{job_id} - WebSocket for real-time progress
- GET /health - Health check
"""
# Disable Hugging Face Hub in production only - must be set before importing cactus
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file for local development
load_dotenv()

# On Render, RENDER=1 is set automatically. Locally allow HF for runtime download.
is_render = os.getenv("RENDER") == "1"
if is_render:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_TOKEN"] = ""
    os.environ["HF_HOME"] = "/opt/render/project/src/.hf_cache"
else:
    # Local dev: use local cache dir
    os.environ["HF_HOME"] = str(Path(__file__).parent / ".hf_cache")

import json
import tempfile
import shutil
import uuid
import asyncio
import logging
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)

from fastapi import FastAPI, File, UploadFile, HTTPException, Form, WebSocket, WebSocketDisconnect, Header, Depends
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image
import cactus

# ─── MongoDB Repositories ──────────────────────────────────────────────────
from mongo_db import (
    get_db, get_user_repo, get_credits_repo, get_ocr_repo, get_session_repo,
    init_mongo, close_mongo, mongo_lifespan,
)
from mongo_schema import User, Credits, OcrJob, OcrItem, generate_userid

# ─── Config ──────────────────────────────────────────────────────────────
MODEL_PATH = Path(__file__).parent / "Model" / "mirage.cact"
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".pdf"}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
MAX_BATCH_SIZE = 10

# ─── Job Tracking (model + JSON persistence live in job_store) ───────────
from job_store import (
    Job, JobItem, JobStatus, ItemStatus,
    jobs, save_jobs, load_jobs, purge_old_jobs, JOB_TTL_HOURS,
)

# WebSocket connections are runtime-only (not persisted).
websocket_connections: Dict[str, List[WebSocket]] = {}

async def broadcast_progress(job_id: str):
    """Send progress update to all connected WebSocket clients."""
    if job_id not in websocket_connections:
        return
    
    job = jobs.get(job_id)
    if not job:
        return
    
    progress_data = {
        "job_id": job_id,
        "status": job.status.value,
        "total": job.total,
        "completed": job.completed,
        "failed": job.failed,
        "progress_percent": int((job.completed + job.failed) / job.total * 100) if job.total > 0 else 0,
        "total_chars_out": job.total_chars_out,
        "total_tokens_est": job.total_tokens_est,
        "items": [
            {
                "id": item.id,
                "filename": item.filename,
                "status": item.status.value,
                "progress": item.progress,
                "error": item.error,
                "result": item.result if item.status == ItemStatus.DONE else None,
                "chars_out": item.chars_out,
                "tokens_est": item.tokens_est,
            }
            for item in job.items
        ]
    }
    
    dead_connections = []
    for ws in websocket_connections[job_id]:
        try:
            await ws.send_json(progress_data)
        except:
            dead_connections.append(ws)
    
    for ws in dead_connections:
        websocket_connections[job_id].remove(ws)

# ─── Load Mirage model once at startup ───────────────────────────────────
vision = None
executor = None

def get_vision():
    global vision
    if vision is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(f"Model not found at {MODEL_PATH}")
        logger.info(f"Loading Mirage model from {MODEL_PATH}")
        vision = cactus.Mirage(weights=str(MODEL_PATH))
        logger.info("Mirage model loaded successfully")
    return vision

def get_executor():
    global executor
    if executor is None:
        from concurrent.futures import ThreadPoolExecutor
        executor = ThreadPoolExecutor(max_workers=1)
    return executor

async def run_mirage_in_thread(mirage, tmp_path, options, language):
    """Run Mirage inference in thread pool to avoid blocking event loop."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        get_executor(),
        lambda: mirage.describe(tmp_path, options=options if options else None, language=language)
    )

# ─── FastAPI app ─────────────────────────────────────────────────────────
app = FastAPI(
    title="Mirage Vision OCR API",
    description="Payment receipt OCR using Mirage Vision (cactus.Mirage)",
    version="1.0.0",
    lifespan=mongo_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8080",
        "http://172.19.144.1:8080",
        "https://paymnet-image-ocr.netlify.app",
        "https://paymnet-image-ocr.com",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def _start_purge_loop():
    """Periodically purge jobs older than JOB_TTL_HOURS so long-lived
    processes (no restart) also clean up .jobs.json."""
    async def _loop():
        while True:
            await asyncio.sleep(3600)  # hourly
            try:
                purge_old_jobs()
            except Exception as e:
                logger.error(f"periodic purge failed: {e}")
    asyncio.create_task(_loop())

# ─── Helpers ─────────────────────────────────────────────────────────────
import io

def validate_file(file: UploadFile) -> None:
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )
    if not file.content_type or not file.content_type.startswith("image/"):
        if ext != ".pdf":
            raise HTTPException(
                status_code=400,
                detail=f"Invalid content type: {file.content_type}. Must be image/ or PDF"
            )

def save_temp_image(file: UploadFile) -> str:
    ext = Path(file.filename).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp_path = tmp.name
    
    try:
        contents = file.file.read()
        if len(contents) > MAX_FILE_SIZE:
            os.unlink(tmp_path)
            raise HTTPException(status_code=413, detail=f"File too large. Max {MAX_FILE_SIZE // (1024*1024)} MB")
        
        if ext == ".pdf":
            # PDF: save directly, Mirage handles PDF natively
            with open(tmp_path, "wb") as f:
                f.write(contents)
        else:
            # Image: verify and convert with PIL
            img = Image.open(io.BytesIO(contents))
            img.verify()
            
            img = Image.open(io.BytesIO(contents))
            img = img.convert("RGB")
            img.save(tmp_path)
        
        return tmp_path
    except Exception as e:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise HTTPException(status_code=400, detail=f"Invalid file: {str(e)}")

# ─── Default payment form schema ────
DEFAULT_FORM_SCHEMA = {
    "Category": {"enum": ["Payment", "Invoice", "Receipt", "Bill", "Statement", "Other"]},
    "Status": {"enum": ["Success", "Failed", "Pending", "Processing", "Unknown"]},
    "Payment Method": {"enum": ["UPI", "Credit Card", "Debit Card", "Net Banking", "Wallet", "Cash", "Other"]},
}

# ─── Request/Response Models ─────────────────────────────────────────────
class JobCreateResponse(BaseModel):
    job_id: str
    status: str
    total: int

class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    total: int
    completed: int
    failed: int
    progress_percent: int
    items: List[Dict]
    created_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    total_chars_out: int = 0
    total_tokens_est: int = 0

class PredictResponse(BaseModel):
    filename: str
    result: Dict

class BatchResponse(BaseModel):
    results: List[Dict]

class HealthResponse(BaseModel):
    status: str
    model: str
    model_loaded: bool
    active_jobs: int


# ─── Auth Models ────────────────────────────────────────────────────────────
class RegisterRequest(BaseModel):
    email: str
    password: str
    full_name: str

class LoginRequest(BaseModel):
    email: str
    password: str

class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: Dict

class UserResponse(BaseModel):
    userid: str
    email: str
    full_name: str
    role: str
    is_active: bool
    is_verified: bool
    created_at: str


# ─── Endpoints ───────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    return {
        "status": "ok",
        "model": "mirage.cact",
        "model_loaded": vision is not None,
        "active_jobs": len([j for j in jobs.values() if j.status in (JobStatus.QUEUED, JobStatus.PROCESSING)])
    }


# ─── Auth Endpoints (Session-based) ────────────────────────────────────────────
from passlib.context import CryptContext
from passlib.hash import pbkdf2_sha256
from datetime import timedelta
from fastapi import Cookie, Response, Request
import hashlib

# Use PBKDF2-SHA256 instead of bcrypt to avoid 72-byte limit on Python 3.14
# PBKDF2-SHA256 has no practical password length limit and is secure
pwd_context = CryptContext(schemes=["pbkdf2_sha256"], deprecated="auto")
SESSION_COOKIE_NAME = "session_id"

def hash_password(password: str) -> str:
    return pwd_context.hash(password)

def verify_password(plain: str, hashed: str) -> bool:
    return pwd_context.verify(plain, hashed)

async def get_current_user(
    request: Request,
    session_id: str = Cookie(None, alias=SESSION_COOKIE_NAME)
) -> User:
    """Get current user from session cookie."""
    if not session_id:
        raise HTTPException(status_code=401, detail="Not authenticated")
    
    session = await get_session_repo().get_valid(session_id)
    if not session:
        raise HTTPException(status_code=401, detail="Session expired or invalid")
    
    # Refresh session expiry on activity
    await get_session_repo().refresh(session_id)
    
    user = await get_user_repo().get_by_userid(session.userid)
    if not user or not user.is_active:
        raise HTTPException(status_code=401, detail="User not found or inactive")
    return user


@app.post("/auth/register", response_model=UserResponse)
async def register(req: RegisterRequest, response: Response, request: Request):
    # Check if email exists
    existing = await get_user_repo().get_by_email(req.email)
    if existing:
        raise HTTPException(status_code=400, detail="Email already registered")
    
    # Create user
    userid = generate_userid()
    user = User(
        userid=userid,
        email=req.email,
        password_hash=hash_password(req.password),
        full_name=req.full_name,
    )
    await get_user_repo().create(user)
    
    # Create default credits (10 free)
    await get_credits_repo().add_credits(userid, 10, "Welcome bonus", "signup")
    
    # Create session
    session = await get_session_repo().create(
        userid, 
        user_agent=request.headers.get("user-agent"),
        ip=request.client.host if request.client else None
    )
    
    # Set session cookie
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=session.session_id,
        httponly=True,
        secure=is_render,  # Only require HTTPS in production (Render)
        samesite="lax",
        max_age=30 * 60,  # 30 minutes
        path="/"
    )
    
    return {
        "userid": user.userid,
        "email": user.email,
        "full_name": user.full_name,
        "role": user.role,
        "is_active": user.is_active,
        "is_verified": user.is_verified,
        "created_at": user.created_at.isoformat(),
    }


@app.post("/auth/login", response_model=UserResponse)
async def login(req: LoginRequest, response: Response, request: Request):
    user = await get_user_repo().get_by_email(req.email)
    if not user or not verify_password(req.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    if not user.is_active:
        raise HTTPException(status_code=403, detail="Account disabled")
    
    await get_user_repo().update_login(user.userid)
    
    # Create session
    session = await get_session_repo().create(
        user.userid,
        user_agent=request.headers.get("user-agent"),
        ip=request.client.host if request.client else None
    )
    
    # Set session cookie
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=session.session_id,
        httponly=True,
        secure=is_render,  # Only require HTTPS in production (Render)
        samesite="lax",
        max_age=30 * 60,
        path="/"
    )
    
    return {
        "userid": user.userid,
        "email": user.email,
        "full_name": user.full_name,
        "role": user.role,
        "is_active": user.is_active,
        "is_verified": user.is_verified,
        "created_at": user.created_at.isoformat(),
    }


@app.post("/auth/logout")
async def logout(response: Response, session_id: str = Cookie(None, alias=SESSION_COOKIE_NAME)):
    if session_id:
        await get_session_repo().delete(session_id)
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/", httponly=True, secure=is_render, samesite="lax")
    return {"message": "Logged out successfully"}


@app.get("/auth/me", response_model=UserResponse)
async def get_me(current_user: User = Depends(get_current_user)):
    return {
        "userid": current_user.userid,
        "email": current_user.email,
        "full_name": current_user.full_name,
        "role": current_user.role,
        "is_active": current_user.is_active,
        "is_verified": current_user.is_verified,
        "created_at": current_user.created_at.isoformat(),
    }


@app.get("/credits/me")
async def get_my_credits(current_user: User = Depends(get_current_user)):
    credits = await get_credits_repo().get_or_create(current_user.userid)
    return {
        "current_balance": credits.current_balance,
        "total_purchased": credits.total_purchased,
        "total_used": credits.total_used,
        "tier": credits.tier.value,
    }


class CreditPurchaseRequest(BaseModel):
    userid: str
    credits: int
    plan_id: str
    stripe_session_id: str
    payment_intent_id: Optional[str] = None
    amount_paid: int
    currency: str


@app.post("/credits/purchase")
async def purchase_credits(req: CreditPurchaseRequest):
    """Add purchased credits to user account (called from Stripe webhook)"""
    # Verify user exists
    user = await get_user_repo().get_by_userid(req.userid)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    
    # Add credits with transaction record
    credits = await get_credits_repo().add_credits(
        userid=req.userid,
        amount=req.credits,
        description=f"Purchased {req.credits} credits ({req.plan_id})",
        reference_id=req.stripe_session_id,
    )
    
    # Update tier based on total purchased
    if credits.total_purchased >= 200:
        await get_credits_repo().set_tier(req.userid, CreditTier.ENTERPRISE)
    elif credits.total_purchased >= 100:
        await get_credits_repo().set_tier(req.userid, CreditTier.PRO)
    elif credits.total_purchased >= 50:
        await get_credits_repo().set_tier(req.userid, CreditTier.STARTER)
    
    return {
        "success": True,
        "current_balance": credits.current_balance,
        "total_purchased": credits.total_purchased,
        "total_used": credits.total_used,
        "tier": credits.tier.value,
    }


# ─── Job Endpoints (Protected) ───────────────────────────────────────────────

@app.post("/jobs", response_model=JobCreateResponse)
async def create_job(
    files: List[UploadFile] = File(...),
    sections: Optional[str] = Form(default=None),
    fields: Optional[str] = Form(default=None),
    mask_format: Optional[str] = Form(default=None),
    conf: Optional[float] = Form(default=None),
    text_conf: Optional[float] = Form(default=None),
    max_objects: Optional[int] = Form(default=None),
    max_text_lines: Optional[int] = Form(default=None),
    max_tokens: Optional[int] = Form(default=None),
    language: Optional[str] = Form(default=None),
    upload_ids: Optional[str] = Form(default=None),  # JSON array of frontend upload IDs
    current_user: User = Depends(get_current_user),
):
    """
    Create a new batch OCR job. Returns job_id for tracking.
    Deducts 1 credit per image from user's balance.
    """
    # Check credits before creating job
    credits = await get_credits_repo().get_or_create(current_user.userid)
    if credits.current_balance < len(files):
        raise HTTPException(status_code=402, detail=f"Insufficient credits. Need {len(files)}, have {credits.current_balance}")
    
    logger.info(f"POST /jobs | {len(files)} files | user={current_user.userid}")
    if len(files) > MAX_BATCH_SIZE:
        raise HTTPException(status_code=400, detail=f"Max {MAX_BATCH_SIZE} images per batch")
    
    # Parse frontend upload IDs if provided
    frontend_ids = []
    if upload_ids:
        try:
            frontend_ids = json.loads(upload_ids)
            if not isinstance(frontend_ids, list):
                frontend_ids = []
        except:
            frontend_ids = []
    
    # Validate and save all files to temp locations first (before request ends)
    temp_files = []
    for idx, file in enumerate(files):
        validate_file(file)
        ext = Path(file.filename).suffix.lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp_path = tmp.name
        
        try:
            contents = file.file.read()
            if len(contents) > MAX_FILE_SIZE:
                os.unlink(tmp_path)
                raise HTTPException(status_code=413, detail=f"File too large. Max {MAX_FILE_SIZE // (1024*1024)} MB")
            
            if ext == ".pdf":
                # PDF: save directly, Mirage handles PDF natively
                with open(tmp_path, "wb") as f:
                    f.write(contents)
            else:
                # Image: verify and convert with PIL
                img = Image.open(io.BytesIO(contents))
                img.verify()
                
                img = Image.open(io.BytesIO(contents))
                img = img.convert("RGB")
                img.save(tmp_path)
            
            temp_files.append((file.filename, tmp_path))
        except Exception as e:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise HTTPException(status_code=400, detail=f"Invalid file: {str(e)}")
    
    # Create job - use first frontend upload ID as job_id if provided
    if frontend_ids and len(frontend_ids) > 0:
        job_id = frontend_ids[0]
    else:
        job_id = str(uuid.uuid4())[:8]
    job = Job(id=job_id, total=len(files))
    
    # Build options
    options = {}
    if sections:
        options["sections"] = [s.strip() for s in sections.split(",")]
    if fields:
        options["fields"] = [f.strip() for f in fields.split(",")]
    if mask_format:
        options["mask_format"] = mask_format
    if conf is not None:
        options["conf"] = conf
    if text_conf is not None:
        options["text_conf"] = text_conf
    if max_objects is not None:
        options["max_objects"] = max_objects
    if max_text_lines is not None:
        options["max_text_lines"] = max_text_lines
    if max_tokens is not None:
        options["max_tokens"] = max_tokens
    
    # Create job items - use frontend upload IDs if provided.
    # frontend_ids layout is [batchId, uploadId0, uploadId1, ...]; item idx maps
    # to frontend_ids[idx + 1] so ids line up with the frontend's backendItemId.
    for idx, (filename, _) in enumerate(temp_files):
        item_id = frontend_ids[idx + 1] if (idx + 1) < len(frontend_ids) else str(uuid.uuid4())[:8]
        item = JobItem(
            id=item_id,
            filename=filename
        )
        job.items.append(item)
    
    jobs[job_id] = job
    save_jobs()
    purge_old_jobs()
    
    # Start processing in background with pre-saved temp files
    asyncio.create_task(process_job(job_id, temp_files, options, language, current_user.userid))
    logger.info(f"Created job {job_id} with {len(temp_files)} items for user {current_user.userid}")
    
    return {
        "job_id": job_id,
        "status": job.status.value,
        "total": job.total
    }

@app.get("/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str, current_user: User = Depends(get_current_user)):
    """Get job status and progress."""
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    # TODO: Add job ownership check when jobs are persisted to MongoDB
    # For now, allow any authenticated user to view (in-memory only)
    
    return {
        "job_id": job.id,
        "status": job.status.value,
        "total": job.total,
        "completed": job.completed,
        "failed": job.failed,
        "progress_percent": int((job.completed + job.failed) / job.total * 100) if job.total > 0 else 0,
        "items": [
            {
                "id": item.id,
                "filename": item.filename,
                "status": item.status.value,
                "progress": item.progress,
                "error": item.error,
                "result": item.result if item.status == ItemStatus.DONE else None
            }
            for item in job.items
        ],
        "created_at": job.created_at.isoformat(),
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "completed_at": job.completed_at.isoformat() if job.completed_at else None,
        "total_chars_out": job.total_chars_out,
        "total_tokens_est": job.total_tokens_est,
    }

@app.websocket("/ws/{job_id}")
async def websocket_progress(websocket: WebSocket, job_id: str):
    """WebSocket for real-time progress updates."""
    await websocket.accept()
    logger.info(f"WebSocket connected for job {job_id}")
    
    if job_id not in websocket_connections:
        websocket_connections[job_id] = []
    websocket_connections[job_id].append(websocket)
    
    # Send initial status
    job = jobs.get(job_id)
    if job:
        await websocket.send_json({
            "job_id": job_id,
            "status": job.status.value,
            "total": job.total,
            "completed": job.completed,
            "failed": job.failed,
            "progress_percent": int((job.completed + job.failed) / job.total * 100) if job.total > 0 else 0,
            "items": [
                {
                    "id": item.id,
                    "filename": item.filename,
                    "status": item.status.value,
                    "progress": item.progress,
                    "error": item.error,
                    "result": item.result if item.status == ItemStatus.DONE else None
                }
                for item in job.items
            ]
        })
    
    try:
        while True:
            # Handle ping/pong for heartbeat
            data = await websocket.receive_text()
            try:
                msg = json.loads(data)
                if msg.get("type") == "ping":
                    await websocket.send_json({"type": "pong"})
            except:
                pass  # Ignore invalid messages
    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected for job {job_id}")
        if job_id in websocket_connections:
            websocket_connections[job_id].remove(websocket)
            if not websocket_connections[job_id]:
                del websocket_connections[job_id]

async def process_job(job_id: str, files: List[tuple], options: Dict, language: Optional[str], userid: str):
    """Background task to process a job."""
    job = jobs.get(job_id)
    if not job:
        return
    
    logger.info(f"Job {job_id} started: {job.total} images")
    job.status = JobStatus.PROCESSING
    job.started_at = datetime.now()
    await broadcast_progress(job_id)
    
    # Deduct credits at start of processing (1 per image)
    try:
        await get_credits_repo().add_credits(
            userid, 
            -job.total, 
            f"OCR processing: {job.total} image(s)", 
            job_id
        )
        logger.info(f"Deducted {job.total} credits from user {userid} for job {job_id}")
    except ValueError as e:
        logger.error(f"Failed to deduct credits for job {job_id}: {e}")
        job.status = JobStatus.FAILED
        job.error = "Insufficient credits"
        await broadcast_progress(job_id)
        save_jobs()
        return
    
    mirage = get_vision()
    
    for idx, ((filename, tmp_path), item) in enumerate(zip(files, job.items)):
        logger.info(f"Job {job_id} | Item {item.id} ({filename}) | Processing {idx+1}/{job.total}")
        item.status = ItemStatus.PROCESSING
        item.progress = 10
        job.status = JobStatus.PROCESSING
        await broadcast_progress(job_id)
        
        try:
            item.progress = 30
            await broadcast_progress(job_id)
            
            logger.info(f"Job {job_id} | Item {item.id} | Running Mirage inference")
            result = await run_mirage_in_thread(mirage, tmp_path, options, language)
            item.progress = 80
            await broadcast_progress(job_id)
            
            item.result = result
            # Compute token/char metrics for this item
            from job_store import _compute_metrics
            chars, tokens = _compute_metrics(result)
            item.chars_out = chars
            item.tokens_est = tokens
            # Aggregate to job
            job.total_chars_out += chars
            job.total_tokens_est += tokens
            item.status = ItemStatus.DONE
            item.progress = 100
            job.completed += 1
            logger.info(f"Job {job_id} | Item {item.id} | Completed successfully")
            
        except Exception as e:
            item.status = ItemStatus.ERROR
            item.error = str(e)
            job.failed += 1
            logger.error(f"Job {job_id} | Item {item.id} | Failed: {e}")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)
        
        # Broadcast with result when done
        await broadcast_progress(job_id)
        save_jobs()
    
    job.status = JobStatus.COMPLETED
    job.completed_at = datetime.now()
    logger.info(f"Job {job_id} finished: {job.completed} completed, {job.failed} failed")
    await broadcast_progress(job_id)
    save_jobs()
    purge_old_jobs()

# ─── Original endpoints (kept for compatibility) ─────────────────────────

@app.post("/predict", response_model=PredictResponse)
async def predict(
    file: UploadFile = File(...),
    sections: Optional[str] = Form(default=None),
    fields: Optional[str] = Form(default=None),
    mask_format: Optional[str] = Form(default=None),
    conf: Optional[float] = Form(default=None),
    text_conf: Optional[float] = Form(default=None),
    max_objects: Optional[int] = Form(default=None),
    max_text_lines: Optional[int] = Form(default=None),
    max_tokens: Optional[int] = Form(default=None),
    language: Optional[str] = Form(default=None)
):
    logger.info(f"POST /predict | file={file.filename}")
    validate_file(file)
    tmp_path = save_temp_image(file)
    
    options = {}
    if sections:
        options["sections"] = [s.strip() for s in sections.split(",")]
    if fields:
        options["fields"] = [f.strip() for f in fields.split(",")]
    if mask_format:
        options["mask_format"] = mask_format
    if conf is not None:
        options["conf"] = conf
    if text_conf is not None:
        options["text_conf"] = text_conf
    if max_objects is not None:
        options["max_objects"] = max_objects
    if max_text_lines is not None:
        options["max_text_lines"] = max_text_lines
    if max_tokens is not None:
        options["max_tokens"] = max_tokens
    
    try:
        mirage = get_vision()
        logger.info(f"Running Mirage inference for {file.filename}")
        result = mirage.describe(tmp_path, options=options if options else None, language=language)
        logger.info(f"Completed /predict for {file.filename}")
        return {"filename": file.filename, "result": result}
    except Exception as e:
        logger.error(f"/predict failed for {file.filename}: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

@app.post("/predict-batch", response_model=BatchResponse)
async def predict_batch(
    files: List[UploadFile] = File(...),
    sections: Optional[str] = Form(default=None),
    fields: Optional[str] = Form(default=None),
    mask_format: Optional[str] = Form(default=None),
    conf: Optional[float] = Form(default=None),
    text_conf: Optional[float] = Form(default=None),
    max_objects: Optional[int] = Form(default=None),
    max_text_lines: Optional[int] = Form(default=None),
    max_tokens: Optional[int] = Form(default=None),
    language: Optional[str] = Form(default=None)
):
    logger.info(f"POST /predict-batch | {len(files)} files")
    if len(files) > MAX_BATCH_SIZE:
        raise HTTPException(status_code=400, detail=f"Max {MAX_BATCH_SIZE} images per batch")
    
    options = {}
    if sections:
        options["sections"] = [s.strip() for s in sections.split(",")]
    if fields:
        options["fields"] = [f.strip() for f in fields.split(",")]
    if mask_format:
        options["mask_format"] = mask_format
    if conf is not None:
        options["conf"] = conf
    if text_conf is not None:
        options["text_conf"] = text_conf
    if max_objects is not None:
        options["max_objects"] = max_objects
    if max_text_lines is not None:
        options["max_text_lines"] = max_text_lines
    if max_tokens is not None:
        options["max_tokens"] = max_tokens
    
    results = []
    for file in files:
        validate_file(file)
        tmp_path = save_temp_image(file)
        try:
            mirage = get_vision()
            logger.info(f"Batch processing {file.filename}")
            result = mirage.describe(tmp_path, options=options if options else None, language=language)
            results.append({"filename": file.filename, "result": result, "error": None})
            logger.info(f"Completed {file.filename}")
        except Exception as e:
            logger.error(f"Batch failed for {file.filename}: {e}")
            results.append({"filename": file.filename, "result": None, "error": str(e)})
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
    
    logger.info(f"/predict-batch completed: {len(results)} results")
    return {"results": results}

@app.post("/extract")
async def extract(
    file: UploadFile = File(...),
    form: str = Form(default=json.dumps(DEFAULT_FORM_SCHEMA))
):
    logger.info(f"POST /extract | file={file.filename}")
    validate_file(file)
    
    try:
        form_schema = json.loads(form)
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=400, detail=f"Invalid form JSON: {e}")
    
    if not form_schema:
        form_schema = {"dummy": {"enum": ["ignore"]}}
    
    for field_name, field_def in form_schema.items():
        if not isinstance(field_def, dict) or "enum" not in field_def:
            raise HTTPException(
                status_code=400,
                detail=f"Field '{field_name}' must be an enum (choice) field. "
                       f"Only enum fields are supported by Mirage extract()."
            )
    
    tmp_path = save_temp_image(file)
    try:
        mirage = get_vision()
        logger.info(f"Running Mirage extract for {file.filename}")
        result = mirage.extract(tmp_path, form_schema)
        logger.info(f"Completed /extract for {file.filename}")
        return {"filename": file.filename, "form": result.get("form", {}), "reasoning": result.get("reasoning", "")}
    except Exception as e:
        logger.error(f"/extract failed for {file.filename}: {e}")
        raise HTTPException(status_code=500, detail=f"Extraction failed: {str(e)}")
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

if __name__ == "__main__":
    import uvicorn
    get_vision()
    uvicorn.run(app, host="0.0.0.0", port=8000)