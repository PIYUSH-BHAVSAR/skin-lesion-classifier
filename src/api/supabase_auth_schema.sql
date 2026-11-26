-- ============================================================================
-- SUPABASE AUTH SCHEMA — Role-Based Access Control + RLS Policies
-- ============================================================================
-- Execute this in the Supabase SQL Editor to set up authentication infrastructure
-- Includes: roles table, RLS policies, test user permissions

-- 1. Create roles table (maps Supabase auth users to app roles)
-- ============================================================================
CREATE TABLE IF NOT EXISTS public.roles (
    id UUID PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE,
    email TEXT NOT NULL UNIQUE,
    role TEXT NOT NULL CHECK (role IN ('admin', 'doctor', 'patient')),
    full_name TEXT,
    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW()
);

-- Add RLS to roles table
ALTER TABLE public.roles ENABLE ROW LEVEL SECURITY;

-- Everyone can read their own role
CREATE POLICY "Users can read own role"
    ON public.roles
    FOR SELECT
    USING (auth.uid() = id);

-- Admins can read all roles
CREATE POLICY "Admins can read all roles"
    ON public.roles
    FOR SELECT
    USING (
        EXISTS (
            SELECT 1 FROM public.roles
            WHERE id = auth.uid() AND role = 'admin'
        )
    );

-- Only service role (API) can insert/update roles
CREATE POLICY "Service role can manage roles"
    ON public.roles
    FOR ALL
    USING (auth.role() = 'service_role')
    WITH CHECK (auth.role() = 'service_role');

-- 2. Update profiles table to include role
-- ============================================================================
ALTER TABLE public.profiles
ADD COLUMN IF NOT EXISTS role TEXT DEFAULT 'patient' CHECK (role IN ('admin', 'doctor', 'patient'));

-- 3. Role-based access to patients
-- ============================================================================
-- Doctors can see their own patients
CREATE POLICY "Doctors can see own patients"
    ON public.profiles
    FOR SELECT
    USING (
        auth.uid() = id OR
        (
            (SELECT role FROM public.roles WHERE id = auth.uid()) = 'doctor' AND
            id IN (
                SELECT patient_id FROM public.doctor_patient_links
                WHERE doctor_id = auth.uid()
            )
        )
    );

-- Patients can see their own profile
CREATE POLICY "Patients can see own profile"
    ON public.profiles
    FOR SELECT
    USING (auth.uid() = id);

-- Admins can see all profiles
CREATE POLICY "Admins can see all profiles"
    ON public.profiles
    FOR SELECT
    USING (
        EXISTS (
            SELECT 1 FROM public.roles
            WHERE id = auth.uid() AND role = 'admin'
        )
    );

-- 4. Role-based access to lesion_cases
-- ============================================================================
-- Patients can see their own cases
CREATE POLICY "Patients can see own cases"
    ON public.lesion_cases
    FOR SELECT
    USING (patient_id = auth.uid());

-- Doctors can see cases for their patients
CREATE POLICY "Doctors can see patient cases"
    ON public.lesion_cases
    FOR SELECT
    USING (
        (SELECT role FROM public.roles WHERE id = auth.uid()) = 'doctor' AND
        patient_id IN (
            SELECT patient_id FROM public.doctor_patient_links
            WHERE doctor_id = auth.uid()
        )
    );

-- Admins can see all cases
CREATE POLICY "Admins can see all cases"
    ON public.lesion_cases
    FOR SELECT
    USING (
        EXISTS (
            SELECT 1 FROM public.roles
            WHERE id = auth.uid() AND role = 'admin'
        )
    );

-- 5. Role-based access to predictions
-- ============================================================================
-- Patients can see their own predictions
CREATE POLICY "Patients can see own predictions"
    ON public.predictions
    FOR SELECT
    USING (
        lesion_case_id IN (
            SELECT id FROM public.lesion_cases
            WHERE patient_id = auth.uid()
        )
    );

-- Doctors can see predictions for their patients
CREATE POLICY "Doctors can see patient predictions"
    ON public.predictions
    FOR SELECT
    USING (
        (SELECT role FROM public.roles WHERE id = auth.uid()) = 'doctor' AND
        lesion_case_id IN (
            SELECT id FROM public.lesion_cases
            WHERE patient_id IN (
                SELECT patient_id FROM public.doctor_patient_links
                WHERE doctor_id = auth.uid()
            )
        )
    );

-- Admins can see all predictions
CREATE POLICY "Admins can see all predictions"
    ON public.predictions
    FOR SELECT
    USING (
        EXISTS (
            SELECT 1 FROM public.roles
            WHERE id = auth.uid() AND role = 'admin'
        )
    );

-- 6. Role-based access to doctor_reviews
-- ============================================================================
-- Doctors can create reviews for their cases
CREATE POLICY "Doctors can create reviews"
    ON public.doctor_reviews
    FOR INSERT
    WITH CHECK (
        (SELECT role FROM public.roles WHERE id = auth.uid()) = 'doctor' AND
        doctor_id = auth.uid()
    );

-- Doctors can see their own reviews
CREATE POLICY "Doctors can see own reviews"
    ON public.doctor_reviews
    FOR SELECT
    USING (doctor_id = auth.uid());

-- Patients can see reviews on their cases
CREATE POLICY "Patients can see reviews on own cases"
    ON public.doctor_reviews
    FOR SELECT
    USING (
        lesion_case_id IN (
            SELECT id FROM public.lesion_cases
            WHERE patient_id = auth.uid()
        )
    );

-- Admins can see all reviews
CREATE POLICY "Admins can see all reviews"
    ON public.doctor_reviews
    FOR SELECT
    USING (
        EXISTS (
            SELECT 1 FROM public.roles
            WHERE id = auth.uid() AND role = 'admin'
        )
    );

-- 7. Grant necessary permissions to service_role
-- ============================================================================
GRANT ALL ON public.profiles TO service_role;
GRANT ALL ON public.roles TO service_role;
GRANT ALL ON public.lesion_cases TO service_role;
GRANT ALL ON public.predictions TO service_role;
GRANT ALL ON public.doctor_reviews TO service_role;
GRANT ALL ON public.doctor_patient_links TO service_role;

-- ============================================================================
-- TEST DATA USERS (will be created via seed script, but schema is ready)
-- ============================================================================
-- Doctor:  dr_smith@clinic.com    / password: Doctor@123
-- Patient: john_doe@patient.com   / password: Patient@123
-- Admin:   admin@system.com       / password: Admin@123

-- Note: Use the seed script (create_test_users.py) to create these users
-- as Supabase auth users + role entries simultaneously
