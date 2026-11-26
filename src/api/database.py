"""
Phase 11 — Supabase Database & Storage Layer
All DB operations and image/gradcam storage go through this module.
Uses service_role key (bypasses RLS) — never expose this key client-side.
"""

import os
import uuid
import logging
from typing import Optional
from datetime import datetime

from supabase import create_client, Client
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Client — singleton, initialized once at import time
# ---------------------------------------------------------------------------

_SUPABASE_URL = os.getenv("SUPABASE_URL", "")
_SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")

_client: Optional[Client] = None


def get_client() -> Client:
    """Return the Supabase client, initializing it on first call."""
    global _client
    if _client is None:
        if not _SUPABASE_URL or not _SUPABASE_SERVICE_KEY:
            raise RuntimeError(
                "SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set in .env"
            )
        _client = create_client(_SUPABASE_URL, _SUPABASE_SERVICE_KEY)
        logger.info("Supabase client initialized: %s", _SUPABASE_URL)
    return _client


def is_configured() -> bool:
    """True if env vars are set — lets the API degrade gracefully when not configured."""
    return bool(_SUPABASE_URL and _SUPABASE_SERVICE_KEY)


# ---------------------------------------------------------------------------
# Storage helpers
# ---------------------------------------------------------------------------

BUCKET_IMAGES  = "lesion-images"
BUCKET_GRADCAM = "gradcam-images"


def upload_image(
    image_bytes: bytes,
    patient_id: str,
    case_id: str,
    content_type: str = "image/jpeg",
) -> tuple[str, str]:
    """
    Upload original lesion image to Supabase Storage.

    Returns:
        (storage_path, public_url)  — public_url is a signed URL valid 1 year
    """
    ext  = "jpg" if "jpeg" in content_type else "png"
    path = f"{patient_id}/{case_id}.{ext}"

    sb = get_client()
    sb.storage.from_(BUCKET_IMAGES).upload(
        path,
        image_bytes,
        {"content-type": content_type, "upsert": "true"},
    )

    signed = sb.storage.from_(BUCKET_IMAGES).create_signed_url(path, 60 * 60 * 24 * 365)
    url    = signed.get("signedURL") or signed.get("signedUrl", "")

    return path, url


def upload_gradcam(
    png_bytes: bytes,
    patient_id: str,
    case_id: str,
) -> tuple[str, str]:
    """
    Upload Grad-CAM overlay PNG to Supabase Storage.

    Returns:
        (storage_path, public_url)
    """
    path = f"{patient_id}/{case_id}_gradcam.png"

    sb = get_client()
    sb.storage.from_(BUCKET_GRADCAM).upload(
        path,
        png_bytes,
        {"content-type": "image/png", "upsert": "true"},
    )

    signed = sb.storage.from_(BUCKET_GRADCAM).create_signed_url(path, 60 * 60 * 24 * 365)
    url    = signed.get("signedURL") or signed.get("signedUrl", "")

    return path, url


# ---------------------------------------------------------------------------
# profiles
# ---------------------------------------------------------------------------

def create_profile(user_id: str, role: str, **kwargs) -> dict:
    """
    Insert or upsert a profile row.
    Called after Supabase Auth creates auth.users row.
    """
    row = {"id": user_id, "role": role, **kwargs}
    result = get_client().table("profiles").upsert(row).execute()
    return result.data[0] if result.data else {}


def get_profile(user_id: str) -> Optional[dict]:
    result = (
        get_client()
        .table("profiles")
        .select("*")
        .eq("id", user_id)
        .maybe_single()
        .execute()
    )
    return result.data


# ---------------------------------------------------------------------------
# doctor_patient_links
# ---------------------------------------------------------------------------

def get_patients_for_doctor(doctor_id: str) -> list[dict]:
    """
    Return all patients linked to a doctor, with their profile info.
    """
    result = (
        get_client()
        .table("doctor_patient_links")
        .select("patient_id, linked_at, profiles!doctor_patient_links_patient_id_fkey(*)")
        .eq("doctor_id", doctor_id)
        .order("linked_at", desc=True)
        .execute()
    )
    return result.data or []


def link_patient_to_doctor(doctor_id: str, patient_id: str) -> dict:
    row    = {"doctor_id": doctor_id, "patient_id": patient_id}
    result = get_client().table("doctor_patient_links").upsert(row).execute()
    return result.data[0] if result.data else {}


# ---------------------------------------------------------------------------
# lesion_cases
# ---------------------------------------------------------------------------

def create_lesion_case(
    patient_id: str,
    clinical_data: dict,
    image_storage_path: str = "",
    image_public_url: str = "",
) -> dict:
    """
    Insert a new lesion_case row.
    clinical_data keys must match the lesion_cases column names exactly.
    """
    row = {
        "id":                   str(uuid.uuid4()),
        "patient_id":           patient_id,
        "image_storage_path":   image_storage_path,
        "image_public_url":     image_public_url,
        "status":               "pending",
        **{k: v for k, v in clinical_data.items() if v is not None},
    }
    result = get_client().table("lesion_cases").insert(row).execute()
    return result.data[0] if result.data else row


def update_lesion_case_status(case_id: str, status: str) -> dict:
    result = (
        get_client()
        .table("lesion_cases")
        .update({"status": status})
        .eq("id", case_id)
        .execute()
    )
    return result.data[0] if result.data else {}


# ---------------------------------------------------------------------------
# predictions
# ---------------------------------------------------------------------------

def save_prediction(
    lesion_case_id: str,
    top_class: str,
    confidence: float,
    cancer_or_not: str,
    risk_category: str,
    mode: str,
    class_probabilities: dict,
    gradcam_storage_path: str = "",
    gradcam_public_url: str = "",
    abcd_scores: Optional[dict] = None,
    shap_explanation: Optional[dict] = None,
    red_flag_triggered: bool = False,
    red_flag_reason: Optional[str] = None,
    e_answers_summary: Optional[dict] = None,
) -> dict:
    """
    Insert prediction row. Called immediately after /predict model inference.
    """
    row = {
        "id":                   str(uuid.uuid4()),
        "lesion_case_id":       lesion_case_id,
        "top_class":            top_class,
        "confidence":           confidence,
        "cancer_or_not":        cancer_or_not,
        "risk_category":        risk_category,
        "mode":                 mode,
        "class_probabilities":  class_probabilities,
        "gradcam_storage_path": gradcam_storage_path,
        "gradcam_public_url":   gradcam_public_url,
        "abcd_scores":          abcd_scores,
        "shap_explanation":     shap_explanation,
        "red_flag_triggered":   red_flag_triggered,
        "red_flag_reason":      red_flag_reason,
        "e_answers_summary":    e_answers_summary,
    }
    result = get_client().table("predictions").insert(row).execute()
    return result.data[0] if result.data else row


def get_prediction_by_case(lesion_case_id: str) -> Optional[dict]:
    result = (
        get_client()
        .table("predictions")
        .select("*")
        .eq("lesion_case_id", lesion_case_id)
        .maybe_single()
        .execute()
    )
    return result.data


# ---------------------------------------------------------------------------
# doctor_reviews
# ---------------------------------------------------------------------------

def save_doctor_review(
    lesion_case_id: str,
    doctor_id: str,
    doctor_verdict: str,
    agree_with_ai: Optional[bool] = None,
    confirmed_diagnosis: Optional[str] = None,
    severity: Optional[str] = None,
    recommended_action: Optional[str] = None,
    notes: Optional[str] = None,
) -> dict:
    """
    Upsert a doctor review (one per doctor per case).
    Also bumps the lesion_case status to 'reviewed'.
    """
    # Fetch prediction id for the case (optional FK)
    pred = get_prediction_by_case(lesion_case_id)
    pred_id = pred["id"] if pred else None

    row = {
        "lesion_case_id":       lesion_case_id,
        "doctor_id":            doctor_id,
        "prediction_id":        pred_id,
        "doctor_verdict":       doctor_verdict,
        "agree_with_ai":        agree_with_ai,
        "confirmed_diagnosis":  confirmed_diagnosis,
        "severity":             severity,
        "recommended_action":   recommended_action,
        "notes":                notes,
        "reviewed_at":          datetime.utcnow().isoformat(),
    }
    result = (
        get_client()
        .table("doctor_reviews")
        .upsert(row, on_conflict="lesion_case_id,doctor_id")
        .execute()
    )

    # Update case status
    update_lesion_case_status(lesion_case_id, "reviewed")

    return result.data[0] if result.data else row


# ---------------------------------------------------------------------------
# patient history (uses the view)
# ---------------------------------------------------------------------------

def get_patient_history(patient_id: str, limit: int = 50) -> list[dict]:
    """
    Return the patient_case_summary view rows for a given patient.
    """
    result = (
        get_client()
        .table("patient_case_summary")
        .select("*")
        .eq("patient_id", patient_id)
        .order("submitted_at", desc=True)
        .limit(limit)
        .execute()
    )
    return result.data or []
