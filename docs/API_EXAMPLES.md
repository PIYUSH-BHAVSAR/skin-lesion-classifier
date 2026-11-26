# API Examples — cURL & Postman

Ready-to-use examples for testing and development.

---

## Table of Contents

1. [Authentication](#1-authentication)
2. [Predictions](#2-predictions)
3. [Patient Management](#3-patient-management)
4. [Doctor Reviews](#4-doctor-reviews)

---

## 1. Authentication

### Health Check (No Auth)

**cURL**:
```bash
curl -X GET http://localhost:8000/health
```

**Postman**:
```
Method: GET
URL: http://localhost:8000/health
Headers: (none)
Body: (none)
```

---

### Signup

**cURL**:
```bash
curl -X POST http://localhost:8000/auth/signup \
  -F "email=patient@example.com" \
  -F "password=SecurePass@123" \
  -F "full_name=John Patient" \
  -F "role=patient"
```

**Postman**:
```
Method: POST
URL: http://localhost:8000/auth/signup
Headers: (auto Content-Type: multipart/form-data)
Body (form-data):
  email: patient@example.com
  password: SecurePass@123
  full_name: John Patient
  role: patient
```

**Save the response** — you'll need `access_token` for next requests!

---

### Login

**cURL**:
```bash
curl -X POST http://localhost:8000/auth/login \
  -F "email=patient@example.com" \
  -F "password=SecurePass@123"
```

**Postman**:
```
Method: POST
URL: http://localhost:8000/auth/login
Headers: (auto Content-Type: multipart/form-data)
Body (form-data):
  email: patient@example.com
  password: SecurePass@123
```

---

### Get Current User

**cURL**:
```bash
TOKEN="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."
curl -X GET http://localhost:8000/auth/me \
  -H "Authorization: Bearer $TOKEN"
```

**Postman**:
```
Method: GET
URL: http://localhost:8000/auth/me
Headers:
  Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
Body: (none)
```

---

### Refresh Token

**cURL**:
```bash
REFRESH_TOKEN="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."
curl -X POST http://localhost:8000/auth/refresh \
  -F "refresh_token=$REFRESH_TOKEN"
```

**Postman**:
```
Method: POST
URL: http://localhost:8000/auth/refresh
Headers: (auto Content-Type: multipart/form-data)
Body (form-data):
  refresh_token: eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
```

---

## 2. Predictions

### POST /predict (Image Only)

**cURL**:
```bash
TOKEN="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."
curl -X POST http://localhost:8000/predict \
  -H "Authorization: Bearer $TOKEN" \
  -F "image=@/path/to/lesion.jpg"
```

**Postman**:
```
Method: POST
URL: http://localhost:8000/predict
Headers:
  Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
Body (form-data):
  image: [select file lesion.jpg]
```

---

### POST /predict (With Clinical Data)

**cURL**:
```bash
TOKEN="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."
PATIENT_ID="550e8400-e29b-41d4-a716-446655440000"

curl -X POST http://localhost:8000/predict \
  -H "Authorization: Bearer $TOKEN" \
  -F "image=@/path/to/lesion.jpg" \
  -F "patient_id=$PATIENT_ID" \
  -F "age=35" \
  -F "sex=MALE" \
  -F "anatom_site=back" \
  -F "fitzpatrick=3" \
  -F "diameter_1=8.5" \
  -F "diameter_2=7.2" \
  -F "itch=True" \
  -F "grew=False" \
  -F "hurt=False" \
  -F "changed=False" \
  -F "bleed=True" \
  -F "elevation=True"
```

**Postman**:
```
Method: POST
URL: http://localhost:8000/predict
Headers:
  Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
Body (form-data):
  image: [select file lesion.jpg]
  patient_id: 550e8400-e29b-41d4-a716-446655440000
  age: 35
  sex: MALE
  anatom_site: back
  fitzpatrick: 3
  diameter_1: 8.5
  diameter_2: 7.2
  itch: True
  grew: False
  hurt: False
  changed: False
  bleed: True
  elevation: True
```

---

### GET Prediction by Case

**cURL**:
```bash
TOKEN="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."
CASE_ID="550e8400-e29b-41d4-a716-446655440005"

curl -X GET "http://localhost:8000/predictions/$CASE_ID" \
  -H "Authorization: Bearer $TOKEN"
```

**Postman**:
```
Method: GET
URL: http://localhost:8000/predictions/550e8400-e29b-41d4-a716-446655440005
Headers:
  Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
Body: (none)
```

---

## 3. Patient Management

### Create Patient (Doctor Only)

**cURL**:
```bash
TOKEN="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."

curl -X POST http://localhost:8000/patients \
  -H "Authorization: Bearer $TOKEN" \
  -F "full_name=Jane Smith" \
  -F "email=jane@example.com" \
  -F "sex=FEMALE" \
  -F "fitzpatrick=4"
```

**Postman**:
```
Method: POST
URL: http://localhost:8000/patients
Headers:
  Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
Body (form-data):
  full_name: Jane Smith
  email: jane@example.com
  sex: FEMALE
  fitzpatrick: 4
```

---

### List Doctor's Patients

**cURL**:
```bash
TOKEN="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."
DOCTOR_ID="550e8400-e29b-41d4-a716-446655440004"

curl -X GET "http://localhost:8000/patients/$DOCTOR_ID" \
  -H "Authorization: Bearer $TOKEN"
```

**Postman**:
```
Method: GET
URL: http://localhost:8000/patients/550e8400-e29b-41d4-a716-446655440004
Headers:
  Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
Body: (none)
```

---

### Get Patient History

**cURL**:
```bash
TOKEN="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."
PATIENT_ID="550e8400-e29b-41d4-a716-446655440003"

curl -X GET "http://localhost:8000/patients/$PATIENT_ID/history?limit=50" \
  -H "Authorization: Bearer $TOKEN"
```

**Postman**:
```
Method: GET
URL: http://localhost:8000/patients/550e8400-e29b-41d4-a716-446655440003/history
Params:
  limit: 50
Headers:
  Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
Body: (none)
```

---

## 4. Doctor Reviews

### Submit Doctor Review

**cURL**:
```bash
TOKEN="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."
CASE_ID="550e8400-e29b-41d4-a716-446655440005"
DOCTOR_ID="550e8400-e29b-41d4-a716-446655440004"

curl -X POST http://localhost:8000/doctor-review \
  -H "Authorization: Bearer $TOKEN" \
  -F "lesion_case_id=$CASE_ID" \
  -F "doctor_id=$DOCTOR_ID" \
  -F "doctor_verdict=Benign nevus, no action needed" \
  -F "agree_with_ai=true" \
  -F "confirmed_diagnosis=NV" \
  -F "severity=low" \
  -F "recommended_action=routine follow-up"
```

**Postman**:
```
Method: POST
URL: http://localhost:8000/doctor-review
Headers:
  Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
Body (form-data):
  lesion_case_id: 550e8400-e29b-41d4-a716-446655440005
  doctor_id: 550e8400-e29b-41d4-a716-446655440004
  doctor_verdict: Benign nevus, no action needed
  agree_with_ai: true
  confirmed_diagnosis: NV
  severity: low
  recommended_action: routine follow-up
```

---

## Postman Collection (JSON)

Import this into Postman as a collection:

```json
{
  "info": {
    "name": "Skin Cancer Detection API",
    "schema": "https://schema.getpostman.com/json/collection/v2.1.0/collection.json"
  },
  "item": [
    {
      "name": "Health",
      "request": {
        "method": "GET",
        "url": {
          "raw": "{{base_url}}/health",
          "host": ["{{base_url}}"],
          "path": ["health"]
        }
      }
    },
    {
      "name": "Auth - Signup",
      "request": {
        "method": "POST",
        "url": {
          "raw": "{{base_url}}/auth/signup",
          "host": ["{{base_url}}"],
          "path": ["auth", "signup"]
        },
        "body": {
          "mode": "formdata",
          "formdata": [
            {"key": "email", "value": "patient@example.com"},
            {"key": "password", "value": "SecurePass@123"},
            {"key": "full_name", "value": "Patient Name"},
            {"key": "role", "value": "patient"}
          ]
        }
      }
    },
    {
      "name": "Auth - Login",
      "request": {
        "method": "POST",
        "url": {
          "raw": "{{base_url}}/auth/login",
          "host": ["{{base_url}}"],
          "path": ["auth", "login"]
        },
        "body": {
          "mode": "formdata",
          "formdata": [
            {"key": "email", "value": "patient@example.com"},
            {"key": "password", "value": "SecurePass@123"}
          ]
        }
      }
    },
    {
      "name": "Auth - Get Me",
      "request": {
        "method": "GET",
        "header": [
          {"key": "Authorization", "value": "Bearer {{access_token}}"}
        ],
        "url": {
          "raw": "{{base_url}}/auth/me",
          "host": ["{{base_url}}"],
          "path": ["auth", "me"]
        }
      }
    },
    {
      "name": "Predict - Image Only",
      "request": {
        "method": "POST",
        "header": [
          {"key": "Authorization", "value": "Bearer {{access_token}}"}
        ],
        "url": {
          "raw": "{{base_url}}/predict",
          "host": ["{{base_url}}"],
          "path": ["predict"]
        },
        "body": {
          "mode": "formdata",
          "formdata": [
            {"key": "image", "type": "file", "src": "/path/to/lesion.jpg"}
          ]
        }
      }
    },
    {
      "name": "Predict - With Clinical Data",
      "request": {
        "method": "POST",
        "header": [
          {"key": "Authorization", "value": "Bearer {{access_token}}"}
        ],
        "url": {
          "raw": "{{base_url}}/predict",
          "host": ["{{base_url}}"],
          "path": ["predict"]
        },
        "body": {
          "mode": "formdata",
          "formdata": [
            {"key": "image", "type": "file", "src": "/path/to/lesion.jpg"},
            {"key": "age", "value": "35"},
            {"key": "sex", "value": "MALE"},
            {"key": "anatom_site", "value": "back"},
            {"key": "fitzpatrick", "value": "3"}
          ]
        }
      }
    }
  ],
  "variable": [
    {"key": "base_url", "value": "http://localhost:8000"},
    {"key": "access_token", "value": ""}
  ]
}
```

---

## Quick Start Script

Save as `test_api.sh`:

```bash
#!/bin/bash

BASE_URL="http://localhost:8000"

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}=== API Test Script ===${NC}\n"

# 1. Health Check
echo -e "${GREEN}1. Health Check${NC}"
curl -s -X GET "$BASE_URL/health" | jq '.'

# 2. Signup
echo -e "\n${GREEN}2. Signup${NC}"
SIGNUP_RESPONSE=$(curl -s -X POST "$BASE_URL/auth/signup" \
  -F "email=testuser@example.com" \
  -F "password=TestPass@123" \
  -F "full_name=Test User" \
  -F "role=patient")

echo "$SIGNUP_RESPONSE" | jq '.'

TOKEN=$(echo "$SIGNUP_RESPONSE" | jq -r '.access_token')
echo "Token: $TOKEN"

# 3. Get User Info
echo -e "\n${GREEN}3. Get User Info${NC}"
curl -s -X GET "$BASE_URL/auth/me" \
  -H "Authorization: Bearer $TOKEN" | jq '.'

# 4. Predict (image only)
echo -e "\n${GREEN}4. Predict (Image Only)${NC}"
curl -s -X POST "$BASE_URL/predict" \
  -H "Authorization: Bearer $TOKEN" \
  -F "image=@/path/to/image.jpg" | jq '.'

echo -e "\n${GREEN}Tests complete!${NC}"
```

Run with:
```bash
chmod +x test_api.sh
./test_api.sh
```

---

## Environment Variables for cURL

Create `.env.sh`:

```bash
#!/bin/bash

export API_BASE="http://localhost:8000"
export PATIENT_EMAIL="patient@example.com"
export PATIENT_PASS="SecurePass@123"
export DOCTOR_EMAIL="doctor@example.com"
export DOCTOR_PASS="SecurePass@123"
export ADMIN_EMAIL="admin@example.com"
export ADMIN_PASS="SecurePass@123"
```

Use with:
```bash
source .env.sh
curl -X POST "$API_BASE/auth/login" \
  -F "email=$PATIENT_EMAIL" \
  -F "password=$PATIENT_PASS"
```

---

## Python Client Example

```python
import requests

BASE_URL = "http://localhost:8000"

# Signup
signup_response = requests.post(
    f"{BASE_URL}/auth/signup",
    data={
        "email": "user@example.com",
        "password": "SecurePass@123",
        "full_name": "User Name",
        "role": "patient"
    }
)

token = signup_response.json()["access_token"]

# Predict
files = {"image": open("lesion.jpg", "rb")}
data = {
    "age": 35,
    "sex": "MALE",
    "anatom_site": "back"
}
headers = {"Authorization": f"Bearer {token}"}

predict_response = requests.post(
    f"{BASE_URL}/predict",
    files=files,
    data=data,
    headers=headers
)

print(predict_response.json())
```

---

## JavaScript/Fetch Example

```javascript
const BASE_URL = "http://localhost:8000";

// Signup
async function signup() {
  const formData = new FormData();
  formData.append("email", "user@example.com");
  formData.append("password", "SecurePass@123");
  formData.append("full_name", "User Name");
  formData.append("role", "patient");

  const response = await fetch(`${BASE_URL}/auth/signup`, {
    method: "POST",
    body: formData
  });

  return response.json();
}

// Predict
async function predict(imageFile, token) {
  const formData = new FormData();
  formData.append("image", imageFile);
  formData.append("age", 35);
  formData.append("sex", "MALE");

  const response = await fetch(`${BASE_URL}/predict`, {
    method: "POST",
    headers: {
      "Authorization": `Bearer ${token}`
    },
    body: formData
  });

  return response.json();
}

// Usage
const authData = await signup();
const token = authData.access_token;

const imageFile = document.querySelector("input[type='file']").files[0];
const prediction = await predict(imageFile, token);
console.log(prediction);
```

---

## Common Issues & Solutions

### 401 Unauthorized
```
❌ Missing or invalid token
✅ Solution: Add Authorization header with valid token from /auth/login
```

### 422 Unprocessable Entity
```
❌ Missing required fields or invalid format
✅ Solution: Check request matches documentation exactly
```

### 500 Internal Server Error
```
❌ Server-side error (model not loaded, DB issue)
✅ Solution: Check API logs, verify models are loaded via GET /health
```

### CORS Error
```
❌ Request blocked by browser (frontend only)
✅ Solution: Check CORS headers configured in API settings
```

---

**All examples ready for integration!** 🚀
