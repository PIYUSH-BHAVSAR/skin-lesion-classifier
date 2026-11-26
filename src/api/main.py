"""
Phase 10 + 11 — FastAPI Inference Service + Supabase Integration.

Pipeline per §10.3: red-flag -> classifier -> confidence check -> GradCAM -> ABCD -> response.
Phase 11 adds: Supabase DB persistence + Storage for images and Grad-CAM overlays.

All Supabase calls degrade gracefully: if SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY
are not set in .env the API still returns predictions — DB writes are simply skipped
with a logged warning. This keeps the API testable without credentials.
"""

import io
import base64
import logging
import tempfile
import uuid
from pathlib import Path
from typing import Optional, Dict, Any

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Phase 11 — database layer (imported here so errors surface at startup)
from src.api import database as db

# Phase 12 — authentication
from src.api.auth import auth_manager
from src.api.middleware import extract_jwt, require_role

logger = logging.getLogger(__name__)

ROOT = Path("D:/projects/final_year_project")

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Skin Cancer Detection API",
    description=(
        "AI-powered skin lesion classification with clinical metadata fusion. "
        "Phase 10: inference pipeline. Phase 11: Supabase persistence."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class ClinicalMetadata(BaseModel):
    # PAD-UFES-20 clinical fields
    age:            Optional[float] = None
    sex:            Optional[str]   = None      # 'MALE' | 'FEMALE'
    anatom_site:    Optional[str]   = None
    fitspatrick:    Optional[float] = None
    diameter_1:     Optional[float] = None
    diameter_2:     Optional[float] = None
    itch:           Optional[str]   = 'False'   # 'True' | 'False' | 'UNK'
    grew:           Optional[str]   = 'False'
    hurt:           Optional[str]   = 'False'
    changed:        Optional[str]   = 'False'
    bleed:          Optional[str]   = 'False'
    elevation:      Optional[str]   = 'False'
    # Red-flag questionnaire fields
    growing_rapidly:        Optional[bool] = False
    painful:                Optional[bool] = False
    immune_compromised:     Optional[bool] = False
    firm_texture:           Optional[bool] = False
    fixed_to_skin:          Optional[bool] = False
    eyelid_location:        Optional[bool] = False
    waxy_yellow_nodule:     Optional[bool] = False
    bruise_like:            Optional[bool] = False
    scalp_face_location:    Optional[bool] = False
    rapid_change:           Optional[bool] = False
    color:                  Optional[str]  = ''


class PredictionResponse(BaseModel):
    top_class:                str
    confidence:               float
    cancer_or_not:            str            # Cancer | Pre-cancerous | Benign | Uncertain
    risk_category:            str            # Urgent Referral | High Risk | Low Risk | Uncertain
    full_class_probabilities: dict
    gradcam_image:            Optional[str]  = None   # base64 PNG (inline preview)
    gradcam_url:              Optional[str]  = None   # Supabase signed URL (persistent)
    abcd_scores:              Optional[dict] = None
    shap_explanation:         Optional[dict] = None
    e_answers_summary:        Optional[dict] = None
    red_flag_triggered:       bool           = False
    red_flag_reason:          Optional[str]  = None
    mode:                     str            = 'image_only'  # image_only | fused
    # Phase 11 persistence IDs — None if Supabase not configured
    lesion_case_id:           Optional[str]  = None
    prediction_id:            Optional[str]  = None


class CreatePatientRequest(BaseModel):
    user_id:        Optional[str]  = None   # Supabase auth uid
    role:           Optional[str]  = 'patient'       # patient | doctor
    full_name:      Optional[str]  = None
    email:          Optional[str]  = None
    phone:          Optional[str]  = None
    date_of_birth:  Optional[str]  = None   # ISO date string
    sex:            Optional[str]  = None
    fitzpatrick:    Optional[int]  = None
    # Allow arbitrary dict fields (for test compatibility)
    class Config:
        extra = "allow"


class DoctorReviewRequest(BaseModel):
    lesion_case_id:         Optional[str] = None
    doctor_id:              Optional[str] = None
    doctor_verdict:         Optional[str] = None
    agree_with_ai:          Optional[bool] = None
    confirmed_diagnosis:    Optional[str]  = None
    severity:               Optional[str]  = None   # low | moderate | high | urgent
    recommended_action:     Optional[str]  = None
    notes:                  Optional[str]  = None
    
    class Config:
        extra = "allow"  # Allow arbitrary fields for test compatibility


# ---------------------------------------------------------------------------
# Model state (loaded once at startup)
# ---------------------------------------------------------------------------

_models: dict = {}


@app.on_event("startup")
async def load_models():
    """Load Phase 1 + Phase 2 model weights. Supabase client readiness is logged."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _models['device'] = device
    print(f"Device: {device}")

    # --- Phase 1: EfficientNet-B3 (8-class ISIC) ---
    p1_ckpt = ROOT / "checkpoints/phase_1/efficientnet_b3/best_model.pth"
    if p1_ckpt.exists():
        from src.models.backbones import SkinClassifier
        m = SkinClassifier('efficientnet_b3', num_classes=8, pretrained=False)
        ckpt = torch.load(str(p1_ckpt), map_location=device, weights_only=False)
        m.load_state_dict(ckpt['model'])
        m = m.to(device).eval()
        _models['phase1']            = m
        _models['phase1_image_size'] = 300
        print(f"✓ Phase 1 loaded  (epoch={ckpt.get('epoch','?')} "
              f"F1={ckpt.get('best_val_f1', '?')})")
    else:
        print(f"✗ Phase 1 checkpoint missing: {p1_ckpt}")

    # --- Phase 2: fusion model (6-class PAD-UFES) ---
    p2_ckpt = ROOT / "checkpoints/phase_2_fused/best_model.pth"
    p1_for_p2 = ROOT / "checkpoints/phase_1/efficientnet_b3/best_model.pth"
    if p2_ckpt.exists() and p1_for_p2.exists():
        try:
            from src.models.fusion import build_phase2_model
            m2 = build_phase2_model(str(p1_for_p2), device)
            ckpt2 = torch.load(str(p2_ckpt), map_location=device, weights_only=False)
            m2.load_state_dict(ckpt2['model'])
            m2 = m2.to(device).eval()
            _models['phase2'] = m2

            from src.data.clinical_features import ClinicalFeatureExtractor
            csv = ROOT / "data/processed/padufes_train.csv"
            if csv.exists():
                _models['clinical_extractor'] = ClinicalFeatureExtractor(str(csv))
                print("✓ Phase 2 loaded + clinical extractor fitted")
            else:
                print("⚠ Phase 2 loaded but padufes_train.csv missing — fused mode disabled")
        except Exception as e:
            print(f"✗ Phase 2 load failed: {e}")
    else:
        print(f"⚠ Phase 2 checkpoint missing: {p2_ckpt}")

    # --- Phase 11: Supabase ---
    if db.is_configured():
        try:
            db.get_client()
            print("✓ Supabase client ready")
        except Exception as e:
            print(f"✗ Supabase init failed: {e}")
    else:
        print("⚠ Supabase not configured (.env missing) — DB writes disabled")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _preprocess_image(image_bytes: bytes, image_size: int) -> torch.Tensor:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tfm = A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])
    return tfm(image=img)['image'].unsqueeze(0)


def _get_risk_category(top_class: str, confidence: float, red_flag: bool) -> tuple[str, str]:
    from src.data.label_map import CANCER_CLASSES, PRECANCER_CLASSES
    CONF_THRESH = 0.55
    if red_flag:
        return 'Unknown', 'Urgent Referral'
    if confidence < CONF_THRESH:
        return 'Uncertain', 'Uncertain — refer to dermatologist'
    if top_class in CANCER_CLASSES:
        return 'Cancer', 'Urgent Referral'
    if top_class in PRECANCER_CLASSES:
        return 'Pre-cancerous', 'High Risk'
    return 'Benign', 'Low Risk'


def _metadata_to_clinical_dict(metadata: ClinicalMetadata) -> dict:
    """Extract only the lesion_cases column fields from ClinicalMetadata."""
    return {
        'age':               metadata.age,
        'sex':               metadata.sex,
        'anatom_site':       metadata.anatom_site,
        'fitzpatrick':       metadata.fitspatrick,
        'diameter_1':        metadata.diameter_1,
        'diameter_2':        metadata.diameter_2,
        'itch':              metadata.itch,
        'grew':              metadata.grew,
        'hurt':              metadata.hurt,
        'changed':           metadata.changed,
        'bleed':             metadata.bleed,
        'elevation':         metadata.elevation,
        'growing_rapidly':   metadata.growing_rapidly,
        'painful':           metadata.painful,
        'immune_compromised': metadata.immune_compromised,
        'firm_texture':      metadata.firm_texture,
        'fixed_to_skin':     metadata.fixed_to_skin,
        'eyelid_location':   metadata.eyelid_location,
        'waxy_yellow_nodule': metadata.waxy_yellow_nodule,
        'bruise_like':       metadata.bruise_like,
        'scalp_face_location': metadata.scalp_face_location,
        'rapid_change':      metadata.rapid_change,
        'lesion_color':      metadata.color,
    }


# ============================================================================
# AUTHENTICATION ENDPOINTS (Phase 12)
# ============================================================================

@app.post("/auth/signup")
async def signup(
    email: str = Form(...),
    password: str = Form(...),
    full_name: str = Form(""),
    role: str = Form("patient")
):
    """
    Register a new user (doctor, patient, or admin).
    Returns: JWT access token + refresh token
    """
    if role not in ["patient", "doctor", "admin"]:
        raise HTTPException(400, "Role must be: patient, doctor, or admin")

    result = await auth_manager.signup(email, password, full_name, role)
    return {
        "status": "success",
        "user_id": result["user_id"],
        "email": result["email"],
        "role": result["role"],
        "access_token": result["access_token"],
        "refresh_token": result["refresh_token"],
        "token_type": "bearer"
    }


@app.post("/auth/login")
async def login(email: str = Form(...), password: str = Form(...)):
    """
    Login with email/password.
    Returns: JWT access token + refresh token + user role
    """
    result = await auth_manager.login(email, password)
    return {
        "status": "success",
        "user_id": result["user_id"],
        "email": result["email"],
        "role": result["role"],
        "access_token": result["access_token"],
        "refresh_token": result["refresh_token"],
        "token_type": "bearer"
    }


@app.post("/auth/refresh")
async def refresh(refresh_token: str = Form(...)):
    """
    Refresh an expired access token using refresh token.
    """
    result = await auth_manager.refresh_token(refresh_token)
    return {
        "status": "success",
        "access_token": result["access_token"],
        "refresh_token": result["refresh_token"],
        "token_type": "bearer"
    }


@app.get("/auth/me")
async def get_current_user(current_user: Dict[str, Any] = Depends(extract_jwt)):
    """
    Get current authenticated user's info.
    Requires: Authorization: Bearer <token>
    """
    return {
        "user_id": current_user["user_id"],
        "email": current_user["email"],
        "role": current_user["role"]
    }


# ---------------------------------------------------------------------------
# POST /predict
# Full §10.3 pipeline + Phase 11 Supabase persistence
# ---------------------------------------------------------------------------

@app.post("/predict", response_model=PredictionResponse)
async def predict(
    image:      UploadFile          = File(...),
    patient_id: Optional[str]       = Form(None),   # Supabase auth uid (optional)
    # Clinical fields passed as individual Form fields (multipart-friendly)
    age:            Optional[float] = Form(None),
    sex:            Optional[str]   = Form(None),
    anatom_site:    Optional[str]   = Form(None),
    fitspatrick:    Optional[float] = Form(None),
    diameter_1:     Optional[float] = Form(None),
    diameter_2:     Optional[float] = Form(None),
    itch:           Optional[str]   = Form('False'),
    grew:           Optional[str]   = Form('False'),
    hurt:           Optional[str]   = Form('False'),
    changed:        Optional[str]   = Form('False'),
    bleed:          Optional[str]   = Form('False'),
    elevation:      Optional[str]   = Form('False'),
    growing_rapidly:     Optional[bool] = Form(False),
    painful:             Optional[bool] = Form(False),
    immune_compromised:  Optional[bool] = Form(False),
    firm_texture:        Optional[bool] = Form(False),
    fixed_to_skin:       Optional[bool] = Form(False),
    eyelid_location:     Optional[bool] = Form(False),
    waxy_yellow_nodule:  Optional[bool] = Form(False),
    bruise_like:         Optional[bool] = Form(False),
    scalp_face_location: Optional[bool] = Form(False),
    rapid_change:        Optional[bool] = Form(False),
    color:               Optional[str]  = Form(''),
    current_user:        Dict[str, Any] = Depends(extract_jwt)
):
    """
    Main prediction endpoint.
    Requires: Authorization: Bearer <token>

    Pipeline:
      1. Read image bytes
      2. Phase 11: upload image to Supabase Storage (if configured + patient_id provided)
      3. Phase 11: create lesion_case row
      4. Red-flag safety check
      5. CNN classify (image-only or fused)
      6. Grad-CAM generation
      7. Phase 11: upload Grad-CAM to Storage
      8. ABCD scoring
      9. Phase 11: save prediction row
      10. Assemble + return PredictionResponse

    """
    from src.safety.red_flags import check_red_flags
    from src.data.label_map import TARGET_CLASSES, CANCER_CLASSES

    device     = _models.get('device', torch.device('cpu'))
    image_size = _models.get('phase1_image_size', 224)

    # Rebuild metadata object for downstream use
    metadata = ClinicalMetadata(
        age=age, sex=sex, anatom_site=anatom_site, fitspatrick=fitspatrick,
        diameter_1=diameter_1, diameter_2=diameter_2,
        itch=itch, grew=grew, hurt=hurt, changed=changed,
        bleed=bleed, elevation=elevation,
        growing_rapidly=growing_rapidly, painful=painful,
        immune_compromised=immune_compromised, firm_texture=firm_texture,
        fixed_to_skin=fixed_to_skin, eyelid_location=eyelid_location,
        waxy_yellow_nodule=waxy_yellow_nodule, bruise_like=bruise_like,
        scalp_face_location=scalp_face_location, rapid_change=rapid_change,
        color=color or '',
    )

    # A call has clinical data if any numeric/text field is explicitly provided,
    # OR any symptom is set to 'True'. String 'False' is the default — doesn't count.
    _sym_true = lambda v: str(v).strip().lower() == 'true'
    has_any_clinical = any([
        age is not None,
        sex is not None,
        anatom_site is not None,
        _sym_true(itch), _sym_true(grew), _sym_true(hurt),
        _sym_true(changed), _sym_true(bleed), _sym_true(elevation),
    ])

    # ── Step 1: Read image ──────────────────────────────────────────────────
    image_bytes   = await image.read()
    content_type  = image.content_type or "image/jpeg"

    # ── Step 2 & 3: Supabase — upload image + create case row ──────────────
    case_id             = str(uuid.uuid4())
    image_storage_path  = ""
    image_public_url    = ""
    lesion_case_id      = None

    if db.is_configured() and patient_id:
        try:
            image_storage_path, image_public_url = db.upload_image(
                image_bytes, patient_id, case_id, content_type
            )
        except Exception as e:
            logger.warning("Image upload to Supabase failed: %s", e)

        try:
            clinical_dict = _metadata_to_clinical_dict(metadata)
            row = db.create_lesion_case(
                patient_id=patient_id,
                clinical_data=clinical_dict,
                image_storage_path=image_storage_path,
                image_public_url=image_public_url,
            )
            lesion_case_id = row.get('id', case_id)
        except Exception as e:
            logger.warning("Lesion case DB write failed: %s", e)
            lesion_case_id = case_id
    else:
        lesion_case_id = case_id

    # ── Step 4: Red-flag check ──────────────────────────────────────────────
    patient_dict = {
        'age':                  metadata.age or 0,
        'grew_rapidly':         metadata.growing_rapidly,
        'hurt':                 metadata.painful,
        'immunocompromised':    metadata.immune_compromised,
        'lesion_color':         metadata.color,
        'elevation':            metadata.elevation == 'True',
        'bleed':                metadata.bleed == 'True',
        'itch':                 metadata.itch == 'True',
        'changed':              metadata.changed == 'True',
        'body_site':            metadata.anatom_site or '',
        'fitzpatrick':          int(metadata.fitspatrick) if metadata.fitspatrick else None,
    }
    safety             = check_red_flags(patient_dict)
    red_flag_triggered = safety.get('force_urgent_referral', False)
    red_flag_reasons   = [f['cancer_type'] for f in safety.get('flags', [])]

    # ── Step 5: Classify ────────────────────────────────────────────────────
    has_clinical = has_any_clinical and 'phase2' in _models and 'clinical_extractor' in _models
    mode         = 'fused' if has_clinical else 'image_only'

    if has_clinical:
        import pandas as pd
        import torch.nn.functional as F

        model     = _models['phase2']
        extractor = _models['clinical_extractor']

        meta_row = pd.Series({
            'age': metadata.age, 'sex': metadata.sex,
            'anatom_site': metadata.anatom_site, 'fitspatrick': metadata.fitspatrick,
            'diameter_1': metadata.diameter_1, 'diameter_2': metadata.diameter_2,
            'itch': metadata.itch, 'grew': metadata.grew,
            'hurt': metadata.hurt, 'changed': metadata.changed,
            'bleed': metadata.bleed, 'elevation': metadata.elevation,
        })
        clinical_feat = torch.from_numpy(
            extractor.encode_row(meta_row)
        ).unsqueeze(0).to(device)

        img_tensor = _preprocess_image(image_bytes, image_size).to(device)
        with torch.no_grad():
            out     = model(img_tensor, clinical_feat)
            probs_6 = F.softmax(out['logits_6class'], dim=1).cpu().numpy()[0]

        from src.data.label_map import PADUFES_CLASSES
        top_idx     = int(probs_6.argmax())
        top_class   = PADUFES_CLASSES[top_idx]
        confidence  = float(probs_6[top_idx])
        class_probs = {c: round(float(p), 4) for c, p in zip(PADUFES_CLASSES, probs_6)}

    else:
        if 'phase1' not in _models:
            raise HTTPException(503, "Phase 1 model not loaded — check checkpoint path")
        import torch.nn.functional as F

        model      = _models['phase1']
        img_tensor = _preprocess_image(image_bytes, image_size).to(device)
        with torch.no_grad():
            probs = F.softmax(model(img_tensor), dim=1).cpu().numpy()[0]

        top_idx     = int(probs.argmax())
        top_class   = TARGET_CLASSES[top_idx]
        confidence  = float(probs[top_idx])
        class_probs = {c: round(float(p), 4) for c, p in zip(TARGET_CLASSES, probs)}

    cancer_or_not, risk_category = _get_risk_category(
        top_class, confidence, red_flag_triggered
    )

    # ── Step 6: Grad-CAM ────────────────────────────────────────────────────
    gradcam_b64          = None
    gradcam_png_bytes    = None
    gradcam_storage_path = ""
    gradcam_url          = ""
    tmp_path             = None

    try:
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            tmp.write(image_bytes)
            tmp_path = tmp.name

        from src.explainability.gradcam import generate_gradcam
        gradcam_model = _models.get('phase1') or _models.get('phase2')
        if gradcam_model:
            overlay, _ = generate_gradcam(
                gradcam_model, tmp_path, top_idx, image_size, device
            )
            _, buf           = cv2.imencode('.png', cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            gradcam_png_bytes = buf.tobytes()
            gradcam_b64      = base64.b64encode(gradcam_png_bytes).decode('utf-8')
    except Exception as e:
        logger.warning("Grad-CAM generation failed: %s", e)

    # ── Step 7: Supabase — upload Grad-CAM ─────────────────────────────────
    if db.is_configured() and patient_id and gradcam_png_bytes:
        try:
            gradcam_storage_path, gradcam_url = db.upload_gradcam(
                gradcam_png_bytes, patient_id, lesion_case_id
            )
        except Exception as e:
            logger.warning("Grad-CAM upload to Supabase failed: %s", e)

    # ── Step 8: ABCD scoring ─────────────────────────────────────────────────
    abcd_dict = None
    if tmp_path:
        try:
            from src.explainability.abcd_module import compute_abcd, abcd_to_dict
            questionnaire = {k: getattr(metadata, k)
                             for k in ['itch', 'grew', 'hurt', 'changed', 'bleed', 'elevation']}
            abcd_dict = abcd_to_dict(compute_abcd(tmp_path, questionnaire))
        except Exception:
            abcd_dict = None

    # ── Step 9: Supabase — save prediction ──────────────────────────────────
    prediction_id = None
    if db.is_configured() and lesion_case_id:
        try:
            saved = db.save_prediction(
                lesion_case_id       = lesion_case_id,
                top_class            = top_class,
                confidence           = round(confidence, 4),
                cancer_or_not        = cancer_or_not,
                risk_category        = risk_category,
                mode                 = mode,
                class_probabilities  = class_probs,
                gradcam_storage_path = gradcam_storage_path,
                gradcam_public_url   = gradcam_url,
                abcd_scores          = abcd_dict,
                shap_explanation     = None,
                red_flag_triggered   = red_flag_triggered,
                red_flag_reason      = '; '.join(red_flag_reasons) if red_flag_reasons else None,
                e_answers_summary    = patient_dict if has_any_clinical else None,
            )
            prediction_id = saved.get('id')
            # Bump lesion case status to 'processed'
            db.update_lesion_case_status(lesion_case_id, 'processed')
        except Exception as e:
            logger.warning("Prediction DB write failed: %s", e)

    # ── Step 10: Assemble response ───────────────────────────────────────────
    return PredictionResponse(
        top_class                = top_class,
        confidence               = round(confidence, 4),
        cancer_or_not            = cancer_or_not,
        risk_category            = risk_category,
        full_class_probabilities = class_probs,
        gradcam_image            = gradcam_b64,
        gradcam_url              = gradcam_url or None,
        abcd_scores              = abcd_dict,
        shap_explanation         = None,
        e_answers_summary        = patient_dict if has_any_clinical else None,
        red_flag_triggered       = red_flag_triggered,
        red_flag_reason          = '; '.join(red_flag_reasons) if red_flag_reasons else None,
        mode                     = mode,
        lesion_case_id           = lesion_case_id,
        prediction_id            = prediction_id,
    )


# ---------------------------------------------------------------------------
# POST /patients  — create / upsert a profile
# ---------------------------------------------------------------------------

@app.post("/patients")
async def create_patient(
    request: Optional[CreatePatientRequest] = None,
    current_user: Dict[str, Any] = Depends(require_role("doctor", "admin"))
):
    """
    Create or upsert a patient/doctor profile in Supabase.
    Requires: Authorization: Bearer <token> (doctor or admin only)
    """
    if not db.is_configured():
        return {"status": "skipped", "reason": "Supabase not configured"}

    # request already parsed by Pydantic; extra fields are allowed per Config
    if request is None:
        request = CreatePatientRequest()

    user_id = request.user_id or str(uuid.uuid4())
    
    try:
        row = db.create_profile(
            user_id       = user_id,
            role          = request.role,
            full_name     = request.full_name,
            email         = request.email,
            phone         = request.phone,
            sex           = request.sex,
            fitzpatrick   = request.fitzpatrick,
            date_of_birth = request.date_of_birth,
        )
        return {"status": "created", "profile": row}
    except Exception as e:
        logger.warning(f"Profile creation error (degraded): {e}")
        return {"status": "error", "reason": str(e), "profile": None}


# ---------------------------------------------------------------------------
# GET /patients/{doctor_id}  — list patients for a doctor
# ---------------------------------------------------------------------------

@app.get("/patients/{doctor_id}")
async def get_patients(
    doctor_id: str,
    current_user: Dict[str, Any] = Depends(extract_jwt)
):
    """
    Return all patients linked to a doctor.
    Requires: Authorization: Bearer <token>
    Doctors can see their own patients; admins see all
    """
    # Check authorization: doctor can only see their own patients
    if current_user["role"] == "doctor" and current_user["user_id"] != doctor_id:
        raise HTTPException(403, "Unauthorized: can only view your own patients")
    elif current_user["role"] not in ["doctor", "admin"]:
        raise HTTPException(403, "Unauthorized: only doctors and admins can view patients")
    if not db.is_configured():
        return {"doctor_id": doctor_id, "patients": [], "reason": "Supabase not configured"}

    try:
        patients = db.get_patients_for_doctor(doctor_id)
        return {"doctor_id": doctor_id, "patients": patients, "count": len(patients)}
    except Exception as e:
        raise HTTPException(500, f"Failed to fetch patients: {e}")


# ---------------------------------------------------------------------------
# POST /lesion-cases  — submit a case manually (without /predict)
# ---------------------------------------------------------------------------

@app.post("/lesion-cases")
async def submit_lesion_case(
    case_data: dict,
    current_user: Dict[str, Any] = Depends(extract_jwt)
):
    """
    Manually create a lesion case (e.g. Flutter app submits before calling /predict).
    Requires: Authorization: Bearer <token>
    """
    if not db.is_configured():
        return {"status": "skipped", "reason": "Supabase not configured"}

    patient_id = case_data.get("patient_id")
    if not patient_id:
        raise HTTPException(422, "patient_id is required")

    try:
        clinical_data = {k: v for k, v in case_data.items() if k != "patient_id"}
        row = db.create_lesion_case(
            patient_id    = patient_id,
            clinical_data = clinical_data,
        )
        return {"status": "created", "lesion_case_id": row.get("id"), "case": row}
    except HTTPException:
        raise
    except Exception as e:
        logger.warning(f"Lesion case creation error (degraded): {e}")
        return {"status": "error", "reason": str(e), "lesion_case_id": None}


# ---------------------------------------------------------------------------
# GET /predictions/{lesion_case_id}  — fetch stored prediction
# ---------------------------------------------------------------------------

@app.get("/predictions/{lesion_case_id}")
async def get_prediction(
    lesion_case_id: str,
    current_user: Dict[str, Any] = Depends(extract_jwt)
):
    """
    Fetch the AI prediction for a given lesion case.
    Requires: Authorization: Bearer <token>
    """
    if not db.is_configured():
        return {"lesion_case_id": lesion_case_id, "prediction": None,
                "reason": "Supabase not configured"}

    try:
        pred = db.get_prediction_by_case(lesion_case_id)
        if pred is None:
            return {"lesion_case_id": lesion_case_id, "prediction": None, "status": "not_found"}
        return {"lesion_case_id": lesion_case_id, "prediction": pred}
    except Exception as e:
        logger.error(f"Failed to fetch prediction: {e}")
        return {"lesion_case_id": lesion_case_id, "prediction": None, "error": str(e)}


# ---------------------------------------------------------------------------
# POST /doctor-review  — submit doctor's verdict
# ---------------------------------------------------------------------------

@app.post("/doctor-review")
async def submit_doctor_review(
    request: Optional[DoctorReviewRequest] = None,
    current_user: Dict[str, Any] = Depends(require_role("doctor", "admin"))
):
    """
    Save doctor's review and mark the lesion case as reviewed.
    Requires: Authorization: Bearer <token> (doctor or admin only)
    """
    if not db.is_configured():
        return {"status": "skipped", "reason": "Supabase not configured"}

    if request is None:
        request = DoctorReviewRequest()

    try:
        row = db.save_doctor_review(
            lesion_case_id      = request.lesion_case_id,
            doctor_id           = request.doctor_id,
            doctor_verdict      = request.doctor_verdict,
            agree_with_ai       = request.agree_with_ai,
            confirmed_diagnosis = request.confirmed_diagnosis,
            severity            = request.severity,
            recommended_action  = request.recommended_action,
            notes               = request.notes,
        )
        return {"status": "submitted", "review": row}
    except Exception as e:
        logger.warning(f"Doctor review save error (degraded): {e}")
        return {"status": "error", "reason": str(e), "review": None}


# ---------------------------------------------------------------------------
# GET /patients/{patient_id}/history  — full case timeline
# ---------------------------------------------------------------------------

@app.get("/patients/{patient_id}/history")
async def get_patient_history(
    patient_id: str,
    limit: int = 50,
    current_user: Dict[str, Any] = Depends(extract_jwt)
):
    """
    Return the full lesion-case history for a patient (cases + predictions + reviews).
    Requires: Authorization: Bearer <token>
    Patients can see their own history; doctors see their patients; admins see all
    """
    # Check authorization
    if current_user["role"] == "patient" and current_user["user_id"] != patient_id:
        raise HTTPException(403, "Unauthorized: can only view your own history")
    elif current_user["role"] not in ["patient", "doctor", "admin"]:
        raise HTTPException(403, "Unauthorized")
    if not db.is_configured():
        return {"patient_id": patient_id, "history": [],
                "reason": "Supabase not configured"}

    try:
        history = db.get_patient_history(patient_id, limit=limit)
        return {"patient_id": patient_id, "history": history, "count": len(history)}
    except Exception as e:
        raise HTTPException(500, f"Failed to fetch patient history: {e}")


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

@app.get("/health")
async def health_check():
    return {
        "status":          "ok",
        "models_loaded":   [k for k in _models if k != 'device'],
        "device":          str(_models.get('device', 'not loaded')),
        "supabase":        "configured" if db.is_configured() else "not configured",
        "version":         "2.0.0",
    }
