# Backend Form Schema for /extract Endpoint

## Frontend PAYMENT_FIELDS Definition
The frontend defines these fields to extract from payment receipts:
- Merchant (string)
- Transaction ID (string)
- Amount (number)
- Date (string)
- Time (string)
- Payment Method (string - sensitive)
- Location (string)
- Tax (number)

## Recommended Form Schema for /extract

```json
{
  "Merchant": {"type": "string", "description": "Merchant or business name"},
  "Transaction ID": {"type": "string", "description": "Unique transaction identifier"},
  "Amount": {"type": "number", "description": "Transaction amount in currency"},
  "Date": {"type": "string", "description": "Transaction date (YYYY-MM-DD or similar)"},
  "Time": {"type": "string", "description": "Transaction time (HH:MM or similar)"},
  "Payment Method": {"type": "string", "description": "Card type, UPI, wallet, etc."},
  "Location": {"type": "string", "description": "Transaction location or branch"},
  "Tax": {"type": "number", "description": "Tax amount if shown"}
}
```

## Current Frontend Bug
Line 126-127 in PaymentOCR.tsx sends empty form:
```typescript
formData.append("form", JSON.stringify({}));
```

## Fixed Frontend Code
```typescript
const formSchema = {
  "Merchant": {"type": "string"},
  "Transaction ID": {"type": "string"},
  "Amount": {"type": "number"},
  "Date": {"type": "string"},
  "Time": {"type": "string"},
  "Payment Method": {"type": "string"},
  "Location": {"type": "string"},
  "Tax": {"type": "number"}
};
formData.append("form", JSON.stringify(formSchema));
```

## Backend Response Format (Already Matches)
```json
{
  "form": {
    "Merchant": "PhonePe",
    "Transaction ID": "T2611o41306075608078909",
    "Amount": 1052,
    "Date": "2026-11-18",
    "Time": "15:11",
    "Payment Method": "UPI",
    "Location": "Gurgaon to gaziabad",
    "Tax": 0
  },
  "reasoning": "lang: en | smartphone screen with status bar..."
}
```

## Alternative: Use /predict-batch
If you don't want structured extraction, use `/predict-batch` which returns full OCR text + objects + scene, then parse on frontend.

---

## Mirage `extract` API Details

The cactus.Mirage `extract()` method accepts a form schema with these field types:

```python
# Supported field types in Mirage
{
    "field_name": {"enum": ["choice1", "choice2", "choice3"]},  # dropdown selection
    "field_name": {"type": "number", "min": 0, "max": 1000000},  # numeric with range
    "field_name": {"type": "string"},  # free text
    "field_name": {"type": "bbox", "link_to": "object_id"},  # bounding box linked to detected object
}
```

### Recommended Schema for Payment Receipts (Mirage-native)

```json
{
  "Merchant": {"type": "string"},
  "Transaction ID": {"type": "string"},
  "Amount": {"type": "number", "min": 0, "max": 10000000},
  "Date": {"type": "string"},
  "Time": {"type": "string"},
  "Payment Method": {"enum": ["UPI", "Credit Card", "Debit Card", "Net Banking", "Wallet", "Cash", "Other"]},
  "Location": {"type": "string"},
  "Tax": {"type": "number", "min": 0, "max": 1000000}
}
```

### How Mirage Processes the Form

1. **Image features** are extracted once by the encoder
2. **Form fields** are evaluated against the same image features
3. **Enum fields** return probabilities for each choice
4. **Number fields** return a value within min/max range
5. **String fields** return short text predictions
6. **All fields** include confidence scores in the response

### Expected Response from Mirage extract()

```json
{
  "form": {
    "Merchant": "PhonePe",
    "Transaction ID": "T2611o41306075608078909",
    "Amount": 1052,
    "Date": "2026-11-18",
    "Time": "15:11",
    "Payment Method": "UPI",
    "Location": "Gurgaon to gaziabad",
    "Tax": 0
  },
  "form_probs": {
    "Payment Method": {"UPI": 0.82, "Credit Card": 0.12, "Debit Card": 0.04, "Net Banking": 0.01, "Wallet": 0.01, "Cash": 0.0, "Other": 0.0}
  },
  "reasoning": "lang: en | smartphone screen with status bar..."
}
```

### Backend Implementation Notes

Current `/extract` endpoint in api.py:
```python
@app.post("/extract")
async def extract(file: UploadFile = File(...), form: str = "{}"):
    form_data = json.loads(form)
    # ...
    result = vision.extract(temp_path, form_data)
    return JSONResponse(content={
        "filename": file.filename,
        "form": result.get("form", {}),
        "reasoning": result.get("reasoning", "")
    })
```

**Missing**: The `form_probs` (confidence scores for enum fields) are not returned. Consider adding:
```python
"form_probs": result.get("form_probs", {})
```

---

## Testing the Form Schema

Run this test to verify the schema works with your model:

```bash
curl -X POST "http://localhost:8000/extract" \
  -F "file=@WhatsApp Image 2026-11-18 at 3.11.06 PM.jpeg" \
  -F 'form={"Merchant": {"type": "string"}, "Transaction ID": {"type": "string"}, "Amount": {"type": "number", "min": 0, "max": 10000000}, "Date": {"type": "string"}, "Time": {"type": "string"}, "Payment Method": {"enum": ["UPI", "Credit Card", "Debit Card", "Net Banking", "Wallet", "Cash", "Other"]}, "Location": {"type": "string"}, "Tax": {"type": "number", "min": 0, "max": 1000000}}'
```