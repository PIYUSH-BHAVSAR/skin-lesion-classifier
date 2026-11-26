# API Endpoints — Complete Documentation
### Request Format | Response Format | Data Types | Input/Output Specifications

**Version**: 2.0.0  
**Framework**: FastAPI  
**Authentication**: JWT Bearer Token (all endpoints except `/health`)  
**Base URL**: `http://localhost:8000` (dev) | `https://api.yourdomain.com` (production)  

---

## Table of Contents
1. [Quick Start](#quick-start)
2. [Authentication Endpoints](#authentication-endpoints)
3. [Prediction Endpoint](#prediction-endpoint)
4. [Patient Management](#patient-management)
5. [Doctor Endpoints](#doctor-endpoints)
6. [Utility Endpoints](#utility-endpoints)
7. [Data Types Reference](#data-types-reference)
8. [Error Codes & Handling](#error-codes--handling)
9. [Role-Based Access Control](#role-based-access-control)

---

## Quick Start

### Token Usage (All Protected Endpoints)

Every request to a protected endpoint **must** include:

```
Authorization: Bearer <access_token>
```

**Example cURL**:
```bash
curl -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "email=user@example.com&password=password123"

# Save the access_token from response, then:
curl -X GET http://localhost:8000/auth/me \
  -H "Authorization: Bearer eyJhbGc..."
```

---

# AUTHENTICATION ENDPOINTS

## 1. POST /auth/signup
**Register a new user (patient, doctor, or admin)**

### Request

**Content-Type**: `application/x-www-form-urlencoded`

| Field | Type | Required | Description |
|---|---|---|---|
| `email` | string | ✅ Yes | User email address (unique per user) |
| `password` | string | ✅ Yes | Password (min 8 chars recommended) |
| `full_name` | string | ❌ No | User's full name |
| `role` | string | ✅ Yes | One of: `patient`, `doctor`, `admin` |

### Request Example

```bash
curl -X POST http://localhost:8000/auth/signup \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "email=johndoe@example.com&password=SecurePass123&full_name=John Doe&role=patient"
```

**Python**:
```python
import requests

response = requests.post(
    "http://localhost:8000/auth/signup",
    data={
        "email": "johndoe@example.com",
        "password": "SecurePass123",
        "full_name": "John Doe",
        "role": "patient"
    }
)
print(response.json())
```

### Response

**Status: 200 OK**

```json
{
  "status": "success",
  "user_id": "550e8400-e29b-41d4-a716-446655440000",
  "email": "johndoe@example.com",
  "role": "patient",
  "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
  "refresh_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
  "token_type": "bearer"
}
```

| Field | Type | Description |
|---|---|---|
| `status` | string | Always `"success"` on 200 |
| `user_id` | string (UUID) | Unique user identifier (Supabase auth uid) |
| `email` | string | Registered email |
| `role` | string | Role assigned (`patient`, `doctor`, or `admin`) |
| `access_token` | string | JWT token for authenticated requests (expires in 24h) |
| `refresh_token` | string | JWT refresh token (long-lived, use to get new access token) |
| `token_type` | string | Always `"bearer"` — use with `Authorization: Bearer <token>` |

### Error Responses

**Status: 400 Bad Request**
```json
{
  "detail": "Role must be: patient, doctor, or admin"
}
```

**Status: 422 Unprocessable Entity**
```json
{
  "detail": "Email already registered"
}
```

---

## 2. POST /auth/login
**Login with email and password**

### Request

**Content-Type**: `application/x-www-form-urlencoded`

| Field | Type | Required | Description |
|---|---|---|---|
| `email` | string | ✅ Yes | Registered email address |
| `password` | string | ✅ Yes | User password |

### Request Example

```bash
curl -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "email=johndoe@example.com&password=SecurePass123"
```

**Python**:
```python
response = requests.post(
    "http://localhost:8000/auth/login",
    data={
        "email": "johndoe@example.com",
        "password": "SecurePass123"
    }
)
print(response.json())
```

### Response

**Status: 200 OK**

```json
{
  "status": "success",
  "user_id": "550e8400-e29b-41d4-a716-446655440000",
  "email": "johndoe@example.com",
  "role": "patient",
  "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
  "refresh_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
  "token_type": "bearer"
}
```

| Field | Type | Description |
|---|---|---|
| `status` | string | `"success"` |
| `user_id` | string (UUID) | User's unique ID |
| `email` | string | Email used for login |
| `role` | string | User's role |
| `access_token` | string | JWT access token (24h expiry) |
| `refresh_token` | string | JWT refresh token (long-lived) |
| `token_type` | string | `"bearer"` |

### Error Responses

**Status: 401 Unauthorized**
```json
{
  "detail": "Invalid email or password"
}
```

---

## 3. POST /auth/refresh
**Get a new access token using a refresh token**

### Request

**Content-Type**: `application/x-www-form-urlencoded`

| Field | Type | Required | Description |
|---|---|---|---|
| `refresh_token` | string | ✅ Yes | Refresh token from login/signup response |

### Request Example

```bash
curl -X POST http://localhost:8000/auth/refresh \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "refresh_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."
```

**Python**:
```python
response = requests.post(
    "http://localhost:8000/auth/refresh",
    data={
        "refresh_token": saved_refresh_token
    }
)
print(response.json())
```

### Response

**Status: 200 OK**

```json
{
  "status": "success",
  "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
  "refresh_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
  "token_type": "bearer"
}
```

| Field | Type | Description |
|---|---|---|
| `status` | string | `"success"` |
| `access_token` | string | New JWT access token (24h expiry) |
| `refresh_token` | string | New refresh token (long-lived) |
| `token_type` | string | `"bearer"` |

### Error Responses

**Status: 401 Unauthorized**
```json
{
  "detail": "Invalid or expired refresh token"
}
```

---

## 4. GET /auth/me
**Get current authenticated user's info**

### Request

**Headers**: `Authorization: Bearer <access_token>`

**No body required**

### Request Example

```bash
curl -X GET http://localhost:8000/auth/me \
  -H "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."
```

**Python**:
```python
response = requests.get(
    "http://localhost:8000/auth/me",
    headers={"Authorization": f"Bearer {access_token}"}
)
print(response.json())
```

### Response

**Status: 200 OK**

```json
{
  "user_id": "550e8400-e29b-41d4-a716-446655440000",
  "email": "johndoe@example.com",
  "role": "patient"
}
```

| Field | Type | Description |
|---|---|---|
| `user_id` | string (UUID) | Authenticated user's unique ID |
| `email` | string | User's registered email |
| `role` | string | User's role (`patient`, `doctor`, or `admin`) |

### Error Responses

**Status: 401 Unauthorized**
```json
{
  "detail": "Missing Authorization header"
}
```

---

# PREDICTION ENDPOINT

## 5. POST /predict
**Main prediction endpoint — classify a skin lesion image**

**Scope**: Image-only OR image + clinical metadata (multimodal)  
**Phase**: Phase 1 (image baseline) or Phase 2 (multimodal fusion)  
**Auth**: Required (JWT Bearer token)

### Request

**Content-Type**: `multipart/form-data`

| Field | Type | Required | Description |
|---|---|---|---|
| `image` | file | ✅ Yes | Image file (JPEG, PNG) — single lesion photo |
| `patient_id` | string | ❌ No | Supabase auth uid (to save to DB) |
| — | — | — | — |
| **Clinical Fields** (all optional — lesion metadata) | — | — | — |
| `age` | float | ❌ No | Patient age in years (0–150) |
| `sex` | string | ❌ No | One of: `MALE`, `FEMALE`, `OTHER` |
| `anatom_site` | string | ❌ No | Lesion location (e.g., `scalp`, `trunk`, `lower_limb`, etc.) |
| `fitspatrick` | float | ❌ No | Fitzpatrick skin type (1–6) |
| `diameter_1` | float | ❌ No | Lesion diameter (mm) |
| `diameter_2` | float | ❌ No | Lesion diameter (mm) — second measurement if elliptical |
| `itch` | string | ❌ No | Does lesion itch? (`True`, `False`, or `UNK`) |
| `grew` | string | ❌ No | Has lesion grown? (`True`, `False`, or `UNK`) |
| `hurt` | string | ❌ No | Does lesion hurt? (`True`, `False`, or `UNK`) |
| `changed` | string | ❌ No | Has lesion changed? (`True`, `False`, or `UNK`) |
| `bleed` | string | ❌ No | Does lesion bleed? (`True`, `False`, or `UNK`) |
| `elevation` | string | ❌ No | Is lesion elevated? (`True`, `False`, or `UNK`) |
| — | — | — | — |
| **Red-Flag Questionnaire** (all optional — from app's E-answers) | — | — | — |
| `growing_rapidly` | boolean | ❌ No | Lesion growing very fast? |
| `painful` | boolean | ❌ No | Painful sensation? |
| `immune_compromised` | boolean | ❌ No | Patient immunocompromised? |
| `firm_texture` | boolean | ❌ No | Firm/hard texture? |
| `fixed_to_skin` | boolean | ❌ No | Fixed to underlying skin? |
| `eyelid_location` | boolean | ❌ No | On eyelid? |
| `waxy_yellow_nodule` | boolean | ❌ No | Waxy/yellow appearance? |
| `bruise_like` | boolean | ❌ No | Bruise-like appearance? |
| `scalp_face_location` | boolean | ❌ No | On scalp/face? |
| `rapid_change` | boolean | ❌ No | Rapid recent change? |
| `color` | string | ❌ No | Lesion color description (e.g., `red`, `purple`, `brown`) |

### Request Example (Image-Only)

```bash
curl -X POST http://localhost:8000/predict \
  -H "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..." \
  -F "image=@lesion_photo.jpg" \
  -F "patient_id=550e8400-e29b-41d4-a716-446655440000"
```

### Request Example (Image + Clinical Metadata)

```bash
curl -X POST http://localhost:8000/predict \
  -H "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..." \
  -F "image=@lesion_photo.jpg" \
  -F "patient_id=550e8400-e29b-41d4-a716-446655440000" \
  -F "age=45" \
  -F "sex=MALE" \
  -F "anatom_site=scalp" \
  -F "fitspatrick=3" \
  -F "itch=True" \
  -F "grew=True" \
  -F "diameter_1=8.5" \
  -F "growing_rapidly=true" \
  -F "color=brown"
```

**Python**:
```python
import requests

with open("lesion_photo.jpg", "rb") as img_file:
    files = {"image": img_file}
    data = {
        "patient_id": "550e8400-e29b-41d4-a716-446655440000",
        "age": 45,
        "sex": "MALE",
        "anatom_site": "scalp",
        "fitspatrick": 3,
        "itch": "True",
        "grew": "True",
        "diameter_1": 8.5,
        "growing_rapidly": True,
        "color": "brown"
    }
    
    response = requests.post(
        "http://localhost:8000/predict",
        files=files,
        data=data,
        headers={"Authorization": f"Bearer {access_token}"}
    )
    print(response.json())
```

### Response

**Status: 200 OK**

```json
{
  "top_class": "MEL",
  "confidence": 0.8742,
  "cancer_or_not": "Cancer",
  "risk_category": "Urgent Referral",
  "full_class_probabilities": {
    "MEL": 0.8742,
    "BCC": 0.0523,
    "SCC": 0.0412,
    "AK": 0.0201,
    "NV": 0.0089,
    "BKL": 0.0023,
    "DF": 0.0006,
    "VASC": 0.0004
  },
  "gradcam_image": "iVBORw0KGgoAAAANSUhEUgAAABIAAAASCAYAAABWzo5XAAAA...",
  "gradcam_url": "https://storage.supabase.co/...gradcam_overlay.png",
  "abcd_scores": {
    "asymmetry": 0.76,
    "border": 0.82,
    "color_variation": 4,
    "diameter_mm": 8.5,
    "abcd_risk_level": "High"
  },
  "shap_explanation": null,
  "e_answers_summary": {
    "age": 45,
    "sex": "MALE",
    "body_site": "scalp",
    "fitzpatrick": 3,
    "bleed": true,
    "itch": true,
    "growing_rapidly": true,
    "lesion_color": "brown"
  },
  "red_flag_triggered": false,
  "red_flag_reason": null,
  "mode": "fused",
  "lesion_case_id": "f47ac10b-58cc-4372-a567-0e02b2c3d479",
  "prediction_id": "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
}
```

| Field | Type | Description |
|---|---|---|
| `top_class` | string | Predicted diagnosis: `MEL`, `BCC`, `SCC`, `AK`, `NV`, `BKL`, `DF`, or `VASC` |
| `confidence` | float (0–1) | Model confidence in the top class prediction (rounded to 4 decimals) |
| `cancer_or_not` | string | Collapsed risk: `Cancer`, `Pre-cancerous`, `Benign`, or `Uncertain` |
| `risk_category` | string | Action recommendation: `Urgent Referral`, `High Risk`, `Low Risk`, or `Uncertain — refer to dermatologist` |
| `full_class_probabilities` | object | Probability for each of 8 classes (sum = 1.0) |
| `gradcam_image` | string (base64 PNG) | Inline Grad-CAM heatmap overlay (for mobile preview); `null` if generation failed |
| `gradcam_url` | string (URL) | Persistent signed URL to Grad-CAM in Supabase Storage; `null` if not saved |
| `abcd_scores` | object | ABCD dermoscopic rule scores (asymmetry, border, color, diameter); `null` if segmentation failed |
| `shap_explanation` | object | SHAP feature importance for clinical branch (Phase 2 only); `null` if Phase 2 not used |
| `e_answers_summary` | object | Echo of provided clinical/E-answers fields (for verification); `null` if image-only mode |
| `red_flag_triggered` | boolean | `true` if rule-based safety layer flagged urgent referral |
| `red_flag_reason` | string | Description of triggered red flags (e.g., "Possible Merkel Cell Carcinoma pattern"); `null` if none |
| `mode` | string | `image_only` (Phase 1) or `fused` (Phase 2 with clinical data) |
| `lesion_case_id` | string (UUID) | Unique case ID (stored in Supabase if `patient_id` provided); `null` if DB write failed |
| `prediction_id` | string (UUID) | Unique prediction ID (stored in Supabase); `null` if DB write failed |

### Error Responses

**Status: 401 Unauthorized**
```json
{
  "detail": "Missing Authorization header"
}
```

**Status: 422 Unprocessable Entity**
```json
{
  "detail": "Invalid image format (must be JPEG or PNG)"
}
```

**Status: 503 Service Unavailable**
```json
{
  "detail": "Phase 1 model not loaded — check checkpoint path"
}
```

---

# PATIENT MANAGEMENT

## 6. POST /patients
**Create or upsert a patient/doctor profile**

**Auth**: Required (doctor or admin only)

### Request

**Content-Type**: `application/json`

```json
{
  "user_id": "550e8400-e29b-41d4-a716-446655440000",
  "role": "patient",
  "full_name": "Jane Smith",
  "email": "jane@example.com",
  "phone": "+1234567890",
  "date_of_birth": "1990-05-15",
  "sex": "FEMALE",
  "fitzpatrick": 4
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `user_id` | string (UUID) | ❌ No | Supabase auth uid (auto-generated if omitted) |
| `role` | string | ✅ Yes | `patient` or `doctor` |
| `full_name` | string | ❌ No | Full name |
| `email` | string | ❌ No | Email address |
| `phone` | string | ❌ No | Phone number |
| `date_of_birth` | string (ISO date) | ❌ No | Date of birth (format: `YYYY-MM-DD`) |
| `sex` | string | ❌ No | `MALE`, `FEMALE`, or `OTHER` |
| `fitzpatrick` | integer | ❌ No | Skin type (1–6) |

### Request Example (cURL)

```bash
curl -X POST http://localhost:8000/patients \
  -H "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..." \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "550e8400-e29b-41d4-a716-446655440000",
    "role": "patient",
    "full_name": "Jane Smith",
    "email": "jane@example.com",
    "sex": "FEMALE",
    "fitzpatrick": 4
  }'
```

**Python**:
```python
response = requests.post(
    "http://localhost:8000/patients",
    json={
        "user_id": "550e8400-e29b-41d4-a716-446655440000",
        "role": "patient",
        "full_name": "Jane Smith",
        "email": "jane@example.com",
        "sex": "FEMALE",
        "fitzpatrick": 4
    },
    headers={"Authorization": f"Bearer {access_token}"}
)
print(response.json())
```

### Response

**Status: 200 OK**

```json
{
  "status": "created",
  "profile": {
    "id": "550e8400-e29b-41d4-a716-446655440000",
    "role": "patient",
    "full_name": "Jane Smith",
    "email": "jane@example.com",
    "phone": "+1234567890",
    "date_of_birth": "1990-05-15",
    "sex": "FEMALE",
    "fitzpatrick": 4,
    "created_at": "2024-08-10T12:34:56Z",
    "updated_at": "2024-08-10T12:34:56Z"
  }
}
```

### Error Responses

**Status: 403 Forbidden**
```json
{
  "detail": "Unauthorized: only doctors and admins can create profiles"
}
```

---

## 7. GET /patients/{doctor_id}
**List all patients linked to a doctor**

**Auth**: Required (doctor or admin)

### Request

**Parameters**:

| Parameter | Type | Required | Description |
|---|---|---|---|
| `doctor_id` | string (UUID) | ✅ Yes | Doctor's user ID (path parameter) |

### Request Example

```bash
curl -X GET http://localhost:8000/patients/550e8400-e29b-41d4-a716-446655440000 \
  -H "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."
```

**Python**:
```python
response = requests.get(
    "http://localhost:8000/patients/550e8400-e29b-41d4-a716-446655440000",
    headers={"Authorization": f"Bearer {access_token}"}
)
print(response.json())
```

### Response

**Status: 200 OK**

```json
{
  "doctor_id": "550e8400-e29b-41d4-a716-446655440000",
  "patients": [
    {
      "id": "660e8400-e29b-41d4-a716-446655440001",
      "full_name": "Jane Smith",
      "email": "jane@example.com",
      "sex": "FEMALE",
      "fitzpatrick": 4,
      "created_at": "2024-08-01T10:00:00Z"
    },
    {
      "id": "770e8400-e29b-41d4-a716-446655440002",
      "full_name": "John Wick",
      "email": "john@example.com",
      "sex": "MALE",
      "fitzpatrick": 3,
      "created_at": "2024-08-05T14:22:00Z"
    }
  ],
  "count": 2
}
```

| Field | Type | Description |
|---|---|---|
| `doctor_id` | string (UUID) | Query parameter (doctor's ID) |
| `patients` | array | List of patient profiles (linked to doctor) |
| `count` | integer | Number of patients |

### Error Responses

**Status: 403 Forbidden**
```json
{
  "detail": "Unauthorized: can only view your own patients"
}
```

---

## 8. GET /patients/{patient_id}/history
**Full case timeline for a patient (cases + predictions + reviews)**

**Auth**: Required (patient can see own; doctor sees linked patients; admin sees all)

### Request

**Parameters**:

| Parameter | Type | Required | Description |
|---|---|---|---|
| `patient_id` | string (UUID) | ✅ Yes | Patient's user ID (path parameter) |
| `limit` | integer | ❌ No | Max number of cases to return (default: 50) |

### Request Example

```bash
curl -X GET "http://localhost:8000/patients/550e8400-e29b-41d4-a716-446655440000/history?limit=10" \
  -H "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."
```

### Response

**Status: 200 OK**

```json
{
  "patient_id": "550e8400-e29b-41d4-a716-446655440000",
  "history": [
    {
      "case_id": "f47ac10b-58cc-4372-a567-0e02b2c3d479",
      "created_at": "2024-08-10T12:34:56Z",
      "clinical_data": {
        "age": 45,
        "sex": "MALE",
        "anatom_site": "scalp",
        "fitzpatrick": 3,
        "diameter_1": 8.5,
        "itch": true,
        "grew": true
      },
      "prediction": {
        "top_class": "MEL",
        "confidence": 0.8742,
        "cancer_or_not": "Cancer",
        "risk_category": "Urgent Referral"
      },
      "doctor_review": {
        "doctor_id": "880e8400-e29b-41d4-a716-446655440003",
        "agreed_with_ai": true,
        "confirmed_diagnosis": "MEL",
        "severity": "high",
        "notes": "Biopsy recommended immediately"
      }
    }
  ],
  "count": 1
}
```

---

# DOCTOR ENDPOINTS

## 9. POST /lesion-cases
**Manually create a lesion case (before calling /predict)**

**Auth**: Required (any authenticated user)

### Request

**Content-Type**: `application/json`

```json
{
  "patient_id": "550e8400-e29b-41d4-a716-446655440000",
  "age": 45,
  "sex": "MALE",
  "anatom_site": "scalp",
  "fitzpatrick": 3,
  "diameter_1": 8.5,
  "diameter_2": 7.2,
  "itch": "True",
  "grew": "False",
  "hurt": "True"
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `patient_id` | string (UUID) | ✅ Yes | Patient's user ID |
| All other fields (clinical metadata) | various | ❌ No | See `/predict` endpoint for field list |

### Request Example

```bash
curl -X POST http://localhost:8000/lesion-cases \
  -H "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..." \
  -H "Content-Type: application/json" \
  -d '{
    "patient_id": "550e8400-e29b-41d4-a716-446655440000",
    "age": 45,
    "sex": "MALE",
    "anatom_site": "scalp"
  }'
```

### Response

**Status: 200 OK**

```json
{
  "status": "created",
  "lesion_case_id": "f47ac10b-58cc-4372-a567-0e02b2c3d479",
  "case": {
    "id": "f47ac10b-58cc-4372-a567-0e02b2c3d479",
    "patient_id": "550e8400-e29b-41d4-a716-446655440000",
    "status": "pending",
    "clinical_data": {
      "age": 45,
      "sex": "MALE",
      "anatom_site": "scalp"
    },
    "created_at": "2024-08-10T12:34:56Z"
  }
}
```

---

## 10. GET /predictions/{lesion_case_id}
**Fetch AI prediction for a lesion case**

**Auth**: Required

### Request

**Parameters**:

| Parameter | Type | Required | Description |
|---|---|---|---|
| `lesion_case_id` | string (UUID) | ✅ Yes | Lesion case ID (path parameter) |

### Request Example

```bash
curl -X GET http://localhost:8000/predictions/f47ac10b-58cc-4372-a567-0e02b2c3d479 \
  -H "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."
```

### Response

**Status: 200 OK**

```json
{
  "lesion_case_id": "f47ac10b-58cc-4372-a567-0e02b2c3d479",
  "prediction": {
    "id": "6ba7b810-9dad-11d1-80b4-00c04fd430c8",
    "top_class": "MEL",
    "confidence": 0.8742,
    "cancer_or_not": "Cancer",
    "risk_category": "Urgent Referral",
    "mode": "fused",
    "class_probabilities": {
      "MEL": 0.8742,
      "BCC": 0.0523,
      "SCC": 0.0412,
      "AK": 0.0201,
      "NV": 0.0089,
      "BKL": 0.0023,
      "DF": 0.0006,
      "VASC": 0.0004
    },
    "created_at": "2024-08-10T12:34:56Z"
  }
}
```

---

## 11. POST /doctor-review
**Submit doctor's verdict and review on a case**

**Auth**: Required (doctor or admin only)

### Request

**Content-Type**: `application/json`

```json
{
  "lesion_case_id": "f47ac10b-58cc-4372-a567-0e02b2c3d479",
  "doctor_id": "880e8400-e29b-41d4-a716-446655440003",
  "doctor_verdict": "Confirmed melanoma",
  "agree_with_ai": true,
  "confirmed_diagnosis": "MEL",
  "severity": "high",
  "recommended_action": "Immediate surgical excision + pathology review",
  "notes": "Patient has elevated ABCD score; family history of melanoma. Biopsy urgently recommended."
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `lesion_case_id` | string (UUID) | ✅ Yes | Lesion case ID |
| `doctor_id` | string (UUID) | ❌ No | Doctor's user ID (auto-filled from token if omitted) |
| `doctor_verdict` | string | ❌ No | Free-text diagnosis summary |
| `agree_with_ai` | boolean | ❌ No | Does doctor agree with AI prediction? |
| `confirmed_diagnosis` | string | ❌ No | Clinically confirmed diagnosis (must match class codes: MEL, BCC, SCC, AK, NV, BKL, DF, VASC) |
| `severity` | string | ❌ No | Severity level: `low`, `moderate`, `high`, or `urgent` |
| `recommended_action` | string | ❌ No | Clinical action recommended (e.g., biopsy, excision, follow-up) |
| `notes` | string | ❌ No | Additional clinical notes |

### Request Example

```bash
curl -X POST http://localhost:8000/doctor-review \
  -H "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..." \
  -H "Content-Type: application/json" \
  -d '{
    "lesion_case_id": "f47ac10b-58cc-4372-a567-0e02b2c3d479",
    "doctor_id": "880e8400-e29b-41d4-a716-446655440003",
    "agree_with_ai": true,
    "confirmed_diagnosis": "MEL",
    "severity": "high",
    "recommended_action": "Surgical excision"
  }'
```

### Response

**Status: 200 OK**

```json
{
  "status": "submitted",
  "review": {
    "id": "9ca7b810-9dad-11d1-80b4-00c04fd430c9",
    "lesion_case_id": "f47ac10b-58cc-4372-a567-0e02b2c3d479",
    "doctor_id": "880e8400-e29b-41d4-a716-446655440003",
    "doctor_verdict": "Confirmed melanoma",
    "agree_with_ai": true,
    "confirmed_diagnosis": "MEL",
    "severity": "high",
    "recommended_action": "Surgical excision",
    "notes": "...",
    "created_at": "2024-08-10T13:00:00Z"
  }
}
```

---

# UTILITY ENDPOINTS

## 12. GET /health
**Health check — verify API and model status**

**Auth**: Not required (public endpoint)

### Request

```bash
curl -X GET http://localhost:8000/health
```

### Response

**Status: 200 OK**

```json
{
  "status": "ok",
  "models_loaded": [
    "phase1",
    "phase1_image_size",
    "phase2",
    "clinical_extractor"
  ],
  "device": "cuda",
  "supabase": "configured",
  "version": "2.0.0"
}
```

| Field | Type | Description |
|---|---|---|
| `status` | string | `"ok"` if API is running |
| `models_loaded` | array | List of loaded model components (empty if loading failed) |
| `device` | string | `"cuda"` (GPU available) or `"cpu"` (fallback) |
| `supabase` | string | `"configured"` if .env credentials present; `"not configured"` otherwise |
| `version` | string | API version |

---

# DATA TYPES REFERENCE

## Class Codes (8-class taxonomy)

| Code | Full Name | Clinical Status | Risk Level |
|---|---|---|---|
| `MEL` | Melanoma | **Malignant** | 🔴 Urgent |
| `BCC` | Basal Cell Carcinoma | **Malignant** | 🔴 Urgent |
| `SCC` | Squamous Cell Carcinoma | **Malignant** | 🔴 Urgent |
| `AK` | Actinic Keratosis | Pre-malignant | 🟠 High |
| `NV` | Melanocytic Nevus | Benign | 🟢 Low |
| `BKL` | Benign Keratosis | Benign | 🟢 Low |
| `DF` | Dermatofibroma | Benign | 🟢 Low |
| `VASC` | Vascular Lesion | Benign | 🟢 Low |

## Fitzpatrick Skin Type (FST)

| Value | Description |
|---|---|
| `1` | Very light (always burns, never tans) |
| `2` | Light (usually burns, tans minimally) |
| `3` | Medium (sometimes burns, tans gradually) |
| `4` | Olive/Brown (rarely burns, tans easily) |
| `5` | Dark brown (very rarely burns, tans very easily) |
| `6` | Very dark (never burns, always deeply tanned) |

## Sex Values

| Value | Description |
|---|---|
| `MALE` | Male |
| `FEMALE` | Female |
| `OTHER` | Other / Prefer not to say |

## Anatomical Sites

Common body site codes (from dermoscopy literature):

| Code | Description |
|---|---|
| `scalp` | Head/scalp |
| `face` | Face (excluding ears) |
| `ear` | Ear |
| `neck` | Neck |
| `trunk` | Chest/back/abdomen |
| `upper_limb` | Arm/forearm/hand |
| `lower_limb` | Thigh/leg/foot |
| `genitalia` | Genital area |
| `acral` | Palms/soles (high-risk sites) |

## Symptom Values (Itch, Grew, Hurt, Changed, Bleed, Elevation)

| Value | Meaning |
|---|---|
| `True` | Symptom present |
| `False` | Symptom absent |
| `UNK` | Unknown |

## Red Flag Severity & Risk Categories

| Value | Meaning | Action |
|---|---|---|
| `Urgent Referral` | High-risk features detected | Immediate dermatology referral |
| `High Risk` | Pre-malignant or concerning features | Schedule appointment within 1–2 weeks |
| `Low Risk` | Benign lesion | Routine follow-up or self-monitoring |
| `Uncertain` | Confidence too low or conflicting signals | Refer to dermatologist for expert assessment |

---

# ERROR CODES & HANDLING

## HTTP Status Codes

| Code | Meaning | Example Scenario |
|---|---|---|
| `200` | OK — Request successful | Prediction returned, user authenticated, case created |
| `400` | Bad Request — Malformed input | Invalid `role` value, missing required field |
| `401` | Unauthorized — Authentication failed | Missing JWT token, invalid password, expired token |
| `403` | Forbidden — Insufficient permissions | Patient trying to access another patient's data, non-admin accessing admin endpoint |
| `404` | Not Found — Resource doesn't exist | Prediction ID doesn't exist, patient not found |
| `422` | Unprocessable Entity — Validation error | Invalid image format, wrong data type for field |
| `500` | Internal Server Error — Server-side issue | Model loading failed, database connection error |
| `503` | Service Unavailable — Model not loaded | Phase 1 checkpoint missing, GPU out of memory |

## Error Response Format

All error responses follow this format:

```json
{
  "detail": "Human-readable error description"
}
```

### Common Errors

**Missing Authorization Header**
```json
{
  "detail": "Missing Authorization header"
}
```

**Invalid Token**
```json
{
  "detail": "Invalid or expired token"
}
```

**Insufficient Permissions**
```json
{
  "detail": "Unauthorized: only doctors and admins can create profiles"
}
```

**Model Not Loaded**
```json
{
  "detail": "Phase 1 model not loaded — check checkpoint path"
}
```

---

# ROLE-BASED ACCESS CONTROL

## Endpoint Access Matrix

| Endpoint | Patient | Doctor | Admin | Public |
|---|---|---|---|---|
| `/health` | ✅ | ✅ | ✅ | ✅ |
| `/auth/signup` | ✅ | ✅ | ✅ | ✅ |
| `/auth/login` | ✅ | ✅ | ✅ | ✅ |
| `/auth/refresh` | ✅ | ✅ | ✅ | ✅ |
| `/auth/me` | ✅ | ✅ | ✅ | ❌ |
| `/predict` | ✅ | ✅ | ✅ | ❌ |
| `/patients` (POST) | ❌ | ✅ | ✅ | ❌ |
| `/patients/{doctor_id}` (GET) | ⚠️ Doctors see own; admins see all | ⚠️ See own patients | ✅ | ❌ |
| `/patients/{patient_id}/history` | ⚠️ Patients see own; doctors see linked; admins see all | ⚠️ See own patients | ✅ | ❌ |
| `/lesion-cases` (POST) | ✅ | ✅ | ✅ | ❌ |
| `/predictions/{case_id}` | ⚠️ Own cases only | ⚠️ Own patients' cases | ✅ | ❌ |
| `/doctor-review` (POST) | ❌ | ✅ | ✅ | ❌ |

**Legend**: ✅ = Full access | ⚠️ = Conditional / scoped access | ❌ = No access

---

## Scoped Access Rules

### Patient Access
- Can call `/predict` on their own lesions
- Can view their own `/history`
- Can retrieve `/predictions` for their own cases only

### Doctor Access
- Can call `/predict` for patients
- Can create patient profiles via `/patients` (POST)
- Can view only their linked patients via `/patients/{doctor_id}`
- Can view history for only their linked patients
- Can retrieve predictions for their patients' cases
- Can submit `/doctor-review` on their patients' cases

### Admin Access
- Can call all endpoints
- Can view all patients, cases, predictions
- Can manage other admins/doctors

---

## Authorization Errors

**Doctor trying to access another doctor's patients**:
```json
{
  "detail": "Unauthorized: can only view your own patients"
}
```

**Non-doctor trying to create a profile**:
```json
{
  "detail": "Unauthorized: only doctors and admins can create profiles"
}
```

---

# QUICK REFERENCE: COMMON WORKFLOWS

## Workflow 1: Patient Self-Screening

1. **Signup**: `POST /auth/signup` → get `access_token`
2. **Predict**: `POST /predict` with image only (image-only mode)
3. **View Result**: response includes `cancer_or_not` + `risk_category`
4. **Share with Doctor**: copy `lesion_case_id` and `prediction_id` to share

## Workflow 2: Doctor Review

1. **Login**: `POST /auth/login` → get `access_token`
2. **List Patients**: `GET /patients/{doctor_id}`
3. **View Patient History**: `GET /patients/{patient_id}/history`
4. **Submit Review**: `POST /doctor-review` with `confirmed_diagnosis`
5. **Verify Update**: check case status changed to "reviewed"

## Workflow 3: Multimodal Prediction (Image + Clinical Data)

1. **Collect**: image + age, sex, lesion diameter, symptoms, Fitzpatrick type
2. **Call**: `POST /predict` with all fields (multimodal mode activated)
3. **Result**: includes clinical metadata explanation + mode = "fused"

---

End of API Documentation. Last Updated: **August 10, 2024**
