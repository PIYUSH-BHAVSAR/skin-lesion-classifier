-- =============================================================================
-- Phase 11 — Supabase Database Schema
-- Skin Cancer Detection App
-- Run this in your Supabase project: Dashboard → SQL Editor → New Query
-- =============================================================================

-- Enable UUID extension (already enabled in Supabase by default)
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";


-- =============================================================================
-- TABLE: profiles
-- One row per authenticated user (patient OR doctor).
-- Supabase Auth creates the auth.users row; this table extends it.
-- =============================================================================
CREATE TABLE IF NOT EXISTS public.profiles (
    id              UUID        PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE,
    role            TEXT        NOT NULL CHECK (role IN ('patient', 'doctor')),
    full_name       TEXT,
    email           TEXT,
    phone           TEXT,
    date_of_birth   DATE,
    sex             TEXT        CHECK (sex IN ('MALE', 'FEMALE', 'OTHER')),
    fitzpatrick     INTEGER     CHECK (fitzpatrick BETWEEN 1 AND 6),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Auto-update updated_at on any row change
CREATE OR REPLACE FUNCTION update_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER profiles_updated_at
    BEFORE UPDATE ON public.profiles
    FOR EACH ROW EXECUTE FUNCTION update_updated_at();


-- =============================================================================
-- TABLE: doctor_patient_links
-- Many-to-many: which doctors can see which patients.
-- =============================================================================
CREATE TABLE IF NOT EXISTS public.doctor_patient_links (
    id          UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
    doctor_id   UUID        NOT NULL REFERENCES public.profiles(id) ON DELETE CASCADE,
    patient_id  UUID        NOT NULL REFERENCES public.profiles(id) ON DELETE CASCADE,
    linked_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (doctor_id, patient_id)
);

CREATE INDEX IF NOT EXISTS idx_dpl_doctor   ON public.doctor_patient_links(doctor_id);
CREATE INDEX IF NOT EXISTS idx_dpl_patient  ON public.doctor_patient_links(patient_id);


-- =============================================================================
-- TABLE: lesion_cases
-- One row per submitted lesion scan (one patient + one image upload).
-- =============================================================================
CREATE TABLE IF NOT EXISTS public.lesion_cases (
    id                  UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
    patient_id          UUID        NOT NULL REFERENCES public.profiles(id) ON DELETE CASCADE,

    -- Image storage
    image_storage_path  TEXT,       -- Supabase Storage path: lesion-images/{patient_id}/{case_id}.jpg
    image_public_url    TEXT,       -- Public URL (if bucket is public) or signed URL

    -- Clinical questionnaire answers (from ClinicalMetadata schema)
    age                 FLOAT,
    sex                 TEXT,
    anatom_site         TEXT,
    fitzpatrick         FLOAT,
    diameter_1          FLOAT,
    diameter_2          FLOAT,
    itch                TEXT        DEFAULT 'False',
    grew                TEXT        DEFAULT 'False',
    hurt                TEXT        DEFAULT 'False',
    changed             TEXT        DEFAULT 'False',
    bleed               TEXT        DEFAULT 'False',
    elevation           TEXT        DEFAULT 'False',

    -- Red-flag questionnaire fields
    growing_rapidly     BOOLEAN     DEFAULT FALSE,
    painful             BOOLEAN     DEFAULT FALSE,
    immune_compromised  BOOLEAN     DEFAULT FALSE,
    firm_texture        BOOLEAN     DEFAULT FALSE,
    fixed_to_skin       BOOLEAN     DEFAULT FALSE,
    eyelid_location     BOOLEAN     DEFAULT FALSE,
    waxy_yellow_nodule  BOOLEAN     DEFAULT FALSE,
    bruise_like         BOOLEAN     DEFAULT FALSE,
    scalp_face_location BOOLEAN     DEFAULT FALSE,
    rapid_change        BOOLEAN     DEFAULT FALSE,
    lesion_color        TEXT,

    status              TEXT        NOT NULL DEFAULT 'pending'
                            CHECK (status IN ('pending', 'processed', 'reviewed')),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TRIGGER lesion_cases_updated_at
    BEFORE UPDATE ON public.lesion_cases
    FOR EACH ROW EXECUTE FUNCTION update_updated_at();

CREATE INDEX IF NOT EXISTS idx_lc_patient   ON public.lesion_cases(patient_id);
CREATE INDEX IF NOT EXISTS idx_lc_status    ON public.lesion_cases(status);
CREATE INDEX IF NOT EXISTS idx_lc_created   ON public.lesion_cases(created_at DESC);


-- =============================================================================
-- TABLE: predictions
-- AI model output for a given lesion_case. One row per case.
-- =============================================================================
CREATE TABLE IF NOT EXISTS public.predictions (
    id                          UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
    lesion_case_id              UUID        NOT NULL UNIQUE
                                            REFERENCES public.lesion_cases(id) ON DELETE CASCADE,

    -- Core prediction output
    top_class                   TEXT        NOT NULL,   -- MEL, BCC, SCC, AK, NV, BKL, DF, VASC
    confidence                  FLOAT       NOT NULL,
    cancer_or_not               TEXT        NOT NULL,   -- Cancer | Pre-cancerous | Benign | Uncertain
    risk_category               TEXT        NOT NULL,   -- Urgent Referral | High Risk | Low Risk | Uncertain
    mode                        TEXT        NOT NULL DEFAULT 'image_only', -- image_only | fused

    -- Full probability distribution (JSONB)
    class_probabilities         JSONB       NOT NULL DEFAULT '{}',

    -- Explainability outputs
    gradcam_storage_path        TEXT,       -- Supabase Storage path for Grad-CAM overlay
    gradcam_public_url          TEXT,
    abcd_scores                 JSONB,      -- {asymmetry, border, color, diameter, tds}
    shap_explanation            JSONB,      -- feature importance values (future)

    -- Red flag output
    red_flag_triggered          BOOLEAN     NOT NULL DEFAULT FALSE,
    red_flag_reason             TEXT,
    e_answers_summary           JSONB,      -- echo of clinical inputs

    created_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_pred_case    ON public.predictions(lesion_case_id);
CREATE INDEX IF NOT EXISTS idx_pred_risk    ON public.predictions(risk_category);
CREATE INDEX IF NOT EXISTS idx_pred_class   ON public.predictions(top_class);


-- =============================================================================
-- TABLE: doctor_reviews
-- Doctor's verdict on a prediction. One row per review.
-- =============================================================================
CREATE TABLE IF NOT EXISTS public.doctor_reviews (
    id                  UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
    lesion_case_id      UUID        NOT NULL REFERENCES public.lesion_cases(id) ON DELETE CASCADE,
    doctor_id           UUID        NOT NULL REFERENCES public.profiles(id) ON DELETE CASCADE,
    prediction_id       UUID        REFERENCES public.predictions(id),

    -- Doctor's assessment
    doctor_verdict      TEXT        NOT NULL,   -- free text or structured label
    agree_with_ai       BOOLEAN,                -- did doctor agree with AI's top_class?
    confirmed_diagnosis TEXT,                   -- final confirmed diagnosis
    severity            TEXT        CHECK (severity IN ('low', 'moderate', 'high', 'urgent')),
    recommended_action  TEXT,                   -- e.g. "biopsy", "watchful waiting", "urgent surgery"
    notes               TEXT,                   -- free text notes

    reviewed_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (lesion_case_id, doctor_id)          -- one review per doctor per case
);

CREATE INDEX IF NOT EXISTS idx_dr_case      ON public.doctor_reviews(lesion_case_id);
CREATE INDEX IF NOT EXISTS idx_dr_doctor    ON public.doctor_reviews(doctor_id);


-- =============================================================================
-- ROW LEVEL SECURITY (RLS)
-- Enable RLS on all tables, then add policies.
-- =============================================================================

ALTER TABLE public.profiles             ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.doctor_patient_links ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.lesion_cases         ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.predictions          ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.doctor_reviews       ENABLE ROW LEVEL SECURITY;


-- profiles: users can read/update their own row
CREATE POLICY "profiles: own row read"   ON public.profiles
    FOR SELECT USING (auth.uid() = id);

CREATE POLICY "profiles: own row update" ON public.profiles
    FOR UPDATE USING (auth.uid() = id);

CREATE POLICY "profiles: insert on signup" ON public.profiles
    FOR INSERT WITH CHECK (auth.uid() = id);

-- profiles: doctors can read their linked patients' profiles
CREATE POLICY "profiles: doctor reads linked patients" ON public.profiles
    FOR SELECT USING (
        EXISTS (
            SELECT 1 FROM public.doctor_patient_links dpl
            WHERE dpl.doctor_id = auth.uid()
              AND dpl.patient_id = profiles.id
        )
    );


-- lesion_cases: patients own their own cases
CREATE POLICY "lesion_cases: patient owns" ON public.lesion_cases
    FOR ALL USING (auth.uid() = patient_id);

-- lesion_cases: doctors can read cases of linked patients
CREATE POLICY "lesion_cases: doctor reads linked" ON public.lesion_cases
    FOR SELECT USING (
        EXISTS (
            SELECT 1 FROM public.doctor_patient_links dpl
            WHERE dpl.doctor_id = auth.uid()
              AND dpl.patient_id = lesion_cases.patient_id
        )
    );

-- lesion_cases: service role (API backend) can do everything
-- This is handled by using the service_role key in the backend — bypasses RLS.


-- predictions: readable by patient who owns the case
CREATE POLICY "predictions: patient reads own" ON public.predictions
    FOR SELECT USING (
        EXISTS (
            SELECT 1 FROM public.lesion_cases lc
            WHERE lc.id = predictions.lesion_case_id
              AND lc.patient_id = auth.uid()
        )
    );

-- predictions: readable by doctor linked to patient
CREATE POLICY "predictions: doctor reads linked" ON public.predictions
    FOR SELECT USING (
        EXISTS (
            SELECT 1 FROM public.lesion_cases lc
            JOIN public.doctor_patient_links dpl ON dpl.patient_id = lc.patient_id
            WHERE lc.id = predictions.lesion_case_id
              AND dpl.doctor_id = auth.uid()
        )
    );


-- doctor_reviews: doctors manage their own reviews
CREATE POLICY "doctor_reviews: doctor owns" ON public.doctor_reviews
    FOR ALL USING (auth.uid() = doctor_id);

-- doctor_reviews: patients can read reviews on their cases
CREATE POLICY "doctor_reviews: patient reads own" ON public.doctor_reviews
    FOR SELECT USING (
        EXISTS (
            SELECT 1 FROM public.lesion_cases lc
            WHERE lc.id = doctor_reviews.lesion_case_id
              AND lc.patient_id = auth.uid()
        )
    );

-- doctor_patient_links: doctors manage their own links
CREATE POLICY "dpl: doctor manages" ON public.doctor_patient_links
    FOR ALL USING (auth.uid() = doctor_id);


-- =============================================================================
-- STORAGE BUCKETS
-- Run these in Supabase Dashboard → Storage, or via the API.
-- Two buckets:
--   lesion-images  — original uploaded images (private, signed URLs)
--   gradcam-images — Grad-CAM overlays (private, signed URLs)
-- =============================================================================

-- NOTE: bucket creation via SQL is not supported in all Supabase versions.
-- Create these manually in Dashboard → Storage → New Bucket:
--   Name: lesion-images   | Public: OFF | File size limit: 10MB
--   Name: gradcam-images  | Public: OFF | File size limit: 5MB

-- Storage RLS policies (run after bucket creation):
-- INSERT INTO storage.buckets (id, name, public) VALUES ('lesion-images', 'lesion-images', false);
-- INSERT INTO storage.buckets (id, name, public) VALUES ('gradcam-images', 'gradcam-images', false);


-- =============================================================================
-- HELPER VIEW: patient_case_summary
-- Used by the patient history endpoint — joins cases + predictions + reviews.
-- =============================================================================
CREATE OR REPLACE VIEW public.patient_case_summary AS
SELECT
    lc.id                   AS case_id,
    lc.patient_id,
    lc.image_public_url,
    lc.anatom_site,
    lc.created_at           AS submitted_at,
    lc.status               AS case_status,

    p.top_class,
    p.confidence,
    p.cancer_or_not,
    p.risk_category,
    p.red_flag_triggered,
    p.gradcam_public_url,
    p.abcd_scores,

    dr.doctor_verdict,
    dr.confirmed_diagnosis,
    dr.severity,
    dr.recommended_action,
    dr.reviewed_at

FROM public.lesion_cases lc
LEFT JOIN public.predictions p      ON p.lesion_case_id = lc.id
LEFT JOIN public.doctor_reviews dr  ON dr.lesion_case_id = lc.id
ORDER BY lc.created_at DESC;
