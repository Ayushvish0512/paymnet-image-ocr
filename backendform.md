# Backend API & Response Schema (Verified)

## Actual Mirage SDK Response Fields (Verified via Testing)

### `/predict` Endpoint (Complete OCR + Scene Understanding)
Returns **full unrestricted** Mirage output:

```json
{
  "filename": "image.png",
  "result": {
    "scene": {
      "background": "white",
      "style": "app screenshot"
    },
    "objects": [
      {
        "id": 1,
        "name": "logo",
        "bbox": [417, 48, 576, 95],
        "score": 0.516,
        "mask": [...],
        "position": "bottom right",
        "description": {"color": "red", "shape": "circular"}
      }
    ],
    "regions": [],
    "text": [
      {
        "string": "Paytm",
        "bbox": [382, 47, 615, 96],
        "score": 0.677
      }
    ],
    "relations": [
      {"subject": 4, "predicate": "part_of", "object": 7}
    ],
    "events": [],
    "reasoning": "lang: en | white and blue rectangular app screen..."
  }
}
```

### `/extract` Endpoint (Structured Form Extraction)
**Only supports `enum` (choice) fields** - verified via testing:

```json
{
  "filename": "image.png",
  "form": {
    "Category": {
      "value": null,
      "probabilities": {
        "Payment": 0.05,
        "Invoice": 0.02,
        "Receipt": 0.01,
        "Bill": 0.01,
        "Statement": 0.01,
        "Other": 0.03,
        "-": 0.87
      }
    }
  },
  "reasoning": ""
}
```

**Field types NOT supported by current Mirage SDK:**
- `type: "string"` → `invalid form: field X is not a choice, count, box or text field`
- `type: "number"` / `count` → same error
- `type: "bbox"` / `box` → same error

**Only `enum` works.**

### Optional Filters for `/predict` and `/predict-batch`
```
sections: scene,objects,text,regions,relations,events,reasoning
fields: bbox,score,mask,etc.
mask_format: polygons|bitmaps|rle
conf: 0.0-1.0 (object detection threshold)
text_conf: 0.0-1.0 (text detection threshold)
max_objects: integer
max_text_lines: integer
max_tokens: integer
language: en|de|fr|es|it|nl|pl
```

### `/predict-batch` Response
```json
{
  "results": [
    {"filename": "img1.png", "result": {...}, "error": null},
    {"filename": "img2.png", "result": null, "error": "Failed: ..."}
  ]
}
```

---

## Frontend Alignment (PaymentOCR.tsx)

### Current Frontend Behavior
- **Uses `/predict`** (not `/extract`) for complete unrestricted output
- **Upload IDs**: UUID-based (`UP-${timestamp}-${random}`)
- **Complete JSON**: Displayed in scrollable viewer with copy button
- **Individual download**: `mirage-ocr-${uploadId}.json`
- **Combined download**: `mirage-vision-ocr-results.json` with all metadata

### Backend Contract (api.py)
```python
# /predict - full output
@app.post("/predict")
async def predict(
    file: UploadFile,
    sections: Optional[str] = Form(None),
    fields: Optional[str] = Form(None),
    mask_format: Optional[str] = Form(None),
    conf: Optional[float] = Form(None),
    text_conf: Optional[float] = Form(None),
    max_objects: Optional[int] = Form(None),
    max_text_lines: Optional[int] = Form(None),
    max_tokens: Optional[int] = Form(None),
    language: Optional[str] = Form(None)
):
    # Returns: {"filename": "...", "result": {...}}

# /predict-batch - batch full output
@app.post("/predict-batch")
async def predict_batch(files: List[UploadFile], ...same filters...):
    # Returns: {"results": [{"filename": "...", "result": {...}, "error": null}]}

# /extract - structured enum extraction only
@app.post("/extract")
async def extract(file: UploadFile, form: str = Form(default=DEFAULT_FORM_SCHEMA)):
    # Only accepts enum fields
    # Returns: {"filename": "...", "form": {...}, "reasoning": "..."}
```

---

## Test Commands (Verified Working)

```bash
# Complete OCR output
curl -X POST "http://localhost:8000/predict" \
  -F "file=@Test image/Title1794396796751.png"

# Filtered output
curl -X POST "http://localhost:8000/predict" \
  -F "file=@Test image/Title1794396796751.png" \
  -F "sections=objects,text" \
  -F "fields=bbox,score"

# Batch
curl -X POST "http://localhost:8000/predict-batch" \
  -F "file=@img1.png" -F "file=@img2.png"

# Structured extraction (enum only)
curl -X POST "http://localhost:8000/extract" \
  -F "file=@img.png" \
  -F 'form={"Category": {"enum": ["Payment", "Receipt", "Other"]}}'

# Health check
curl http://localhost:8000/health
```

---

## Summary: What Works / What Doesn't

| Feature | Status | Notes |
|---------|--------|-------|
| Complete OCR (`/predict`) | ✅ Works | Full scene, objects, text, relations, reasoning |
| Batch OCR (`/predict-batch`) | ✅ Works | Sequential, up to 10 images |
| Structured extraction (`/extract`) | ⚠️ Limited | Only `enum` fields supported |
| Free text extraction | ❌ Not supported | Mirage SDK rejects `type: "string"` |
| Numeric extraction | ❌ Not supported | Mirage SDK rejects `count` |
| Bounding box extraction | ❌ Not supported | Mirage SDK rejects `box` |
| Model loads once at startup | ✅ Done | Global `vision` instance |
| Temp file cleanup | ✅ Done | After each request |
| File validation | ✅ Done | PNG, JPG, JPEG, WEBP, PDF |
| CORS enabled | ✅ Done | All origins |

---

## Version 1 Scope Compliance

✅ Mirage-only (no LLM, no external APIs)
✅ Sequential batch processing
✅ Complete JSON output visibility
✅ Individual + combined downloads
✅ Upload ID tracking
✅ `mirage.cact` only (21.6 MB)
✅ No database, no Supabase
✅ No parallel processing