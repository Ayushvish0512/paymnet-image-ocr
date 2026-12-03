#!/usr/bin/env python3
"""
FastAPI backend for Mirage Vision OCR.
Endpoints:
- POST /extract - Structured form extraction from single image
- POST /predict - Full OCR + scene understanding from single image
- POST /predict-batch - Batch OCR for multiple images
- GET /health - Health check
"""
import os
import json
import tempfile
import shutil
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image
import cactus

# ─── Config ──────────────────────────────────────────────────────────────
MODEL_PATH = Path(__file__).parent / "Model" / "mirage.cact"
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".pdf"}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
MAX_BATCH_SIZE = 10

# ─── Load Mirage model once at startup ───────────────────────────────────
vision = None

def get_vision():
    global vision
    if vision is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(f"Model not found at {MODEL_PATH}")
        vision = cactus.Mirage(weights=str(MODEL_PATH))
    return vision

# ─── FastAPI app ─────────────────────────────────────────────────────────
app = FastAPI(
    title="Mirage Vision OCR API",
    description="Payment receipt OCR using Mirage Vision (cactus.Mirage)",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Helpers ─────────────────────────────────────────────────────────────
def validate_file(file: UploadFile) -> None:
    """Validate uploaded file type and size."""
    # Check extension
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )
    
    # Check content type
    if not file.content_type or not file.content_type.startswith("image/"):
        if ext != ".pdf":
            raise HTTPException(
                status_code=400,
                detail=f"Invalid content type: {file.content_type}. Must be image/ or PDF"
            )

def save_temp_image(file: UploadFile) -> str:
    """Save uploaded file to temp location and return path."""
    ext = Path(file.filename).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp_path = tmp.name
    
    try:
        contents = file.file.read()
        if len(contents) > MAX_FILE_SIZE:
            os.unlink(tmp_path)
            raise HTTPException(status_code=413, detail=f"File too large. Max {MAX_FILE_SIZE // (1024*1024)} MB")
        
        # Validate it's a real image by opening with PIL
        img = Image.open(io.BytesIO(contents))
        img.verify()
        
        # Re-open and save as RGB (Mirage expects RGB)
        img = Image.open(io.BytesIO(contents))
        img = img.convert("RGB")
        img.save(tmp_path)
        
        return tmp_path
    except Exception as e:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise HTTPException(status_code=400, detail=f"Invalid image: {str(e)}")

# Need io import
import io

# ─── Default payment form schema (generic - user can override) ────
# Mirage only supports enum (choice) fields for structured extraction.
# For complete OCR output, use /predict endpoint instead.
DEFAULT_FORM_SCHEMA = {
    "Category": {"enum": ["Payment", "Invoice", "Receipt", "Bill", "Statement", "Other"]},
    "Status": {"enum": ["Success", "Failed", "Pending", "Processing", "Unknown"]},
}

# ─── Request/Response Models ─────────────────────────────────────────────
class ExtractResponse(BaseModel):
    filename: str
    form: dict
    reasoning: Optional[str] = None

class PredictResponse(BaseModel):
    filename: str
    result: dict

class BatchResponse(BaseModel):
    results: List[dict]

class HealthResponse(BaseModel):
    status: str
    model: str
    model_loaded: bool

# ─── Endpoints ───────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    return {
        "status": "ok",
        "model": "mirage.cact",
        "model_loaded": vision is not None
    }

@app.post("/extract", response_model=ExtractResponse)
async def extract(
    file: UploadFile = File(...),
    form: str = Form(default=json.dumps(DEFAULT_FORM_SCHEMA))
):
    """
    Structured form extraction from payment receipt image.
    
    - **file**: Image file (PNG, JPG, JPEG, WEBP, PDF)
    - **form**: JSON string defining extraction schema (enum fields only)
    
    Returns extracted values with probabilities for each enum choice.
    """
    validate_file(file)
    
    # Parse form schema
    try:
        form_schema = json.loads(form)
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=400, detail=f"Invalid form JSON: {e}")
    
    if not form_schema:
        raise HTTPException(status_code=400, detail="Form schema cannot be empty")
    
    # Validate form fields are enums (only supported type)
    for field_name, field_def in form_schema.items():
        if not isinstance(field_def, dict) or "enum" not in field_def:
            raise HTTPException(
                status_code=400,
                detail=f"Field '{field_name}' must be an enum (choice) field. "
                       f"Only enum fields are supported by Mirage. "
                       f"Format: {{\"field\": {{\"enum\": [\"choice1\", \"choice2\"]}}}}"
            )
        if not isinstance(field_def["enum"], list) or len(field_def["enum"]) == 0:
            raise HTTPException(
                status_code=400,
                detail=f"Field '{field_name}' enum must be a non-empty list"
            )
    
    # Save temp file
    tmp_path = save_temp_image(file)
    
    try:
        # Run Mirage extraction
        mirage = get_vision()
        result = mirage.extract(tmp_path, form_schema)
        
        return {
            "filename": file.filename,
            "form": result.get("form", {}),
            "reasoning": result.get("reasoning", "")
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Extraction failed: {str(e)}")
    finally:
        # Cleanup temp file
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)):
    """
    Full OCR + scene understanding from image.
    
    Returns complete Mirage output: scene, objects, text, regions, relations, reasoning.
    """
    validate_file(file)
    
    tmp_path = save_temp_image(file)
    
    try:
        mirage = get_vision()
        result = mirage.describe(tmp_path)
        
        return {
            "filename": file.filename,
            "result": result
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

@app.post("/predict-batch", response_model=BatchResponse)
async def predict_batch(files: List[UploadFile] = File(...)):
    """
    Batch OCR for multiple images (sequential processing).
    
    Returns list of results for each image.
    """
    if len(files) > MAX_BATCH_SIZE:
        raise HTTPException(status_code=400, detail=f"Max {MAX_BATCH_SIZE} images per batch")
    
    results = []
    
    for file in files:
        validate_file(file)
        tmp_path = save_temp_image(file)
        
        try:
            mirage = get_vision()
            result = mirage.describe(tmp_path)
            results.append({
                "filename": file.filename,
                "result": result,
                "error": None
            })
        except Exception as e:
            results.append({
                "filename": file.filename,
                "result": None,
                "error": str(e)
            })
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
    
    return {"results": results}

# ─── Run ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    # Pre-load model on startup
    get_vision()
    uvicorn.run(app, host="0.0.0.0", port=8000)