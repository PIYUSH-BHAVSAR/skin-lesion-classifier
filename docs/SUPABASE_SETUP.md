# Supabase Setup Guide — Phase 11

Complete walkthrough to set up your Supabase project for the skin cancer detection API.

---

## 1. Create a Supabase Account & Project

1. Go to **https://supabase.com**
2. Click **"Start your project"** or sign in if you have an account
3. Click **"New Project"** in the dashboard
   - **Name**: `skin-cancer-api` (or your choice)
   - **Database Password**: Create a strong password (save this somewhere safe)
   - **Region**: Choose closest to you (e.g., US-East if in US)
   - Click **"Create new project"**

**This takes 1-2 minutes.** You'll see a "Provisioning" spinner.

---

## 2. Get Your API Keys

Once the project is ready:

1. Go to **Settings → API** in the left sidebar
2. You'll see:
   - **Project URL** — copy this → `SUPABASE_URL`
   - **Service Role Secret** — copy this → `SUPABASE_SERVICE_ROLE_KEY`
   - **Anon Public** — copy this → `SUPABASE_ANON_KEY` (for Flutter later)

3. Create a `.env` file in your project root:
   ```
   SUPABASE_URL=https://your-project-ref.supabase.co
   SUPABASE_SERVICE_ROLE_KEY=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
   SUPABASE_ANON_KEY=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
   ```

**⚠️ IMPORTANT:** Never commit `.env` to git. Add `.env` to `.gitignore`.

---

## 3. Create Database Schema

1. Go to **SQL Editor** in the left sidebar
2. Click **"New Query"**
3. Copy the entire contents of `src/api/supabase_schema.sql`
4. Paste into the SQL editor
5. Click **"Run"** (or Ctrl+Enter)

You should see green checkmarks next to each successful statement.

**Expected tables created:**
- `profiles`
- `doctor_patient_links`
- `lesion_cases`
- `predictions`
- `doctor_reviews`

---

## 4. Create Storage Buckets

1. Go to **Storage** in the left sidebar
2. Click **"New Bucket"**
   - **Name**: `lesion-images`
   - **Public bucket**: OFF (private)
   - **File size limit**: 10 MB
   - Click **"Create Bucket"**

3. Repeat for second bucket:
   - **Name**: `gradcam-images`
   - **Public bucket**: OFF
   - **File size limit**: 5 MB
   - Click **"Create Bucket"**

---

## 5. Enable Row Level Security (RLS) Policies

The schema includes RLS policies, but you may need to verify they're enabled:

1. Go to **Authentication → Policies** (or **SQL Editor**)
2. For each table (profiles, lesion_cases, predictions, doctor_reviews, doctor_patient_links):
   - Open the table
   - Ensure **RLS is enabled** (toggle in top right)
   - Policies should already be in place from the schema

**What this means:**
- Patients can only see their own data
- Doctors can only see their linked patients' data
- Backend (service role) bypasses RLS and can access everything

---

## 6. Verify Connection (Optional but Recommended)

Run this Python script to test the connection:

```python
# test_supabase_connection.py
import os
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

url = os.getenv("SUPABASE_URL")
key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")

if not url or not key:
    print("❌ .env not found or incomplete")
    exit(1)

client = create_client(url, key)

# Test DB connection
try:
    result = client.table("profiles").select("*").limit(1).execute()
    print("✓ Database connection OK")
except Exception as e:
    print(f"✗ Database connection failed: {e}")

# Test storage
try:
    buckets = client.storage.list_buckets()
    bucket_names = [b.name for b in buckets]
    print(f"✓ Storage buckets found: {bucket_names}")
    if "lesion-images" in bucket_names and "gradcam-images" in bucket_names:
        print("✓ All required buckets present")
    else:
        print("⚠ Missing buckets — create them in Supabase dashboard → Storage")
except Exception as e:
    print(f"✗ Storage check failed: {e}")
```

Run it:
```powershell
python test_supabase_connection.py
```

Expected output:
```
✓ Database connection OK
✓ Storage buckets found: ['lesion-images', 'gradcam-images']
✓ All required buckets present
```

---

## 7. Summary — What You've Set Up

| Item | Location |
|---|---|
| **Database** | Supabase Dashboard → SQL Editor |
| **Tables** | profiles, doctor_patient_links, lesion_cases, predictions, doctor_reviews |
| **RLS Policies** | Automatic (schema includes them) |
| **Storage Buckets** | Storage → lesion-images, gradcam-images |
| **API Keys** | Settings → API |
| **Env File** | `.env` in project root (never commit) |

---

## 8. Ready to Deploy

Once this is done:

1. Copy `.env.example` → `.env`
2. Fill in your Supabase credentials
3. Start the FastAPI server:
   ```powershell
   python -m uvicorn src.api.main:app --reload
   ```
4. The API will now automatically:
   - Store images in Supabase Storage (lesion-images bucket)
   - Save predictions to the database (predictions table)
   - Upload Grad-CAM overlays (gradcam-images bucket)
   - Manage patient/doctor links and reviews

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set` | Create `.env` file with credentials from Supabase dashboard |
| `Connection refused` | Check SUPABASE_URL is correct (no typos) |
| `Bucket not found: lesion-images` | Create buckets in Supabase Storage dashboard |
| `Permission denied` | Ensure you're using service_role key (not anon key) on backend |
| `Table profiles does not exist` | Run the schema SQL in Supabase SQL Editor |

---

## Next Steps

After Supabase is set up:

1. ✅ Run test suite: `python test_api_endpoints.py`
   - /predict will now save to DB + Storage
   - /patients, /lesion-cases, /doctor-review endpoints fully functional

2. ✅ Test manually with curl or Postman:
   ```bash
   curl -X POST http://localhost:8000/predict \
     -F "image=@test_image.jpg" \
     -F "patient_id=<your-user-id>" \
     -F "age=45" \
     -F "sex=MALE"
   ```

3. ✅ Next phase: Flutter app integration (uses SUPABASE_ANON_KEY from .env)
