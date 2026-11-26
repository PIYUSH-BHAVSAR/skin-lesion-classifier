-- ============================================================================
-- CREATE TEST USERS DIRECTLY IN SUPABASE (FINAL VERSION)
-- Execute this in the Supabase SQL Editor
-- ============================================================================

-- Enable pgcrypto extension if not already enabled
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- Test user credentials:
-- Doctor:  dr_smith@clinic.com       / password: Doctor@123      (role: doctor)
-- Patient: john_doe@patient.com      / password: Patient@123     (role: patient)
-- Admin:   admin@system.com          / password: Admin@123       (role: admin)

-- Step 1: Create users in auth.users table using Supabase's pgsodium (proper password hashing)
-- ============================================================================

WITH new_users AS (
    INSERT INTO auth.users (
        id,
        instance_id,
        email,
        encrypted_password,
        email_confirmed_at,
        raw_app_meta_data,
        raw_user_meta_data,
        created_at,
        updated_at,
        aud,
        is_super_admin
    ) VALUES (
        gen_random_uuid(),
        '00000000-0000-0000-0000-000000000000',
        'dr_smith@clinic.com',
        crypt('Doctor@123', gen_salt('bf')),
        NOW(),
        '{"provider":"email","providers":["email"]}',
        '{"full_name":"Dr. Smith","role":"doctor"}',
        NOW(),
        NOW(),
        'authenticated',
        false
    ),
    (
        gen_random_uuid(),
        '00000000-0000-0000-0000-000000000000',
        'john_doe@patient.com',
        crypt('Patient@123', gen_salt('bf')),
        NOW(),
        '{"provider":"email","providers":["email"]}',
        '{"full_name":"John Doe","role":"patient"}',
        NOW(),
        NOW(),
        'authenticated',
        false
    ),
    (
        gen_random_uuid(),
        '00000000-0000-0000-0000-000000000000',
        'admin@system.com',
        crypt('Admin@123', gen_salt('bf')),
        NOW(),
        '{"provider":"email","providers":["email"]}',
        '{"full_name":"System Admin","role":"admin"}',
        NOW(),
        NOW(),
        'authenticated',
        false
    )
    ON CONFLICT (email) DO NOTHING
    RETURNING id, email
)
INSERT INTO public.roles (id, email, role, full_name)
SELECT 
    id,
    email,
    CASE 
        WHEN email = 'dr_smith@clinic.com' THEN 'doctor'
        WHEN email = 'john_doe@patient.com' THEN 'patient'
        WHEN email = 'admin@system.com' THEN 'admin'
        ELSE 'patient'
    END,
    CASE 
        WHEN email = 'dr_smith@clinic.com' THEN 'Dr. Smith'
        WHEN email = 'john_doe@patient.com' THEN 'John Doe'
        WHEN email = 'admin@system.com' THEN 'System Admin'
        ELSE ''
    END
FROM new_users
ON CONFLICT (email) DO NOTHING;

-- Verify users were created
SELECT id, email, email_confirmed_at FROM auth.users 
WHERE email IN ('dr_smith@clinic.com', 'john_doe@patient.com', 'admin@system.com');

-- Verify roles were created
SELECT id, email, role, full_name FROM public.roles 
WHERE email IN ('dr_smith@clinic.com', 'john_doe@patient.com', 'admin@system.com');
