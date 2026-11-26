const BASE_URL = 'http://localhost:8000';

let memoryToken = localStorage.getItem('skin_admin_token') || null;
let currentAdminUser = JSON.parse(localStorage.getItem('skin_admin_user') || 'null');

export const api = {
  getToken: () => memoryToken,
  getUser: () => currentAdminUser,

  setAuth: (token, user) => {
    memoryToken = token;
    currentAdminUser = user;
    if (token) {
      localStorage.setItem('skin_admin_token', token);
      localStorage.setItem('skin_admin_user', JSON.stringify(user));
    } else {
      localStorage.removeItem('skin_admin_token');
      localStorage.removeItem('skin_admin_user');
    }
  },

  logout: () => {
    api.setAuth(null, null);
  },

  // GET /health — fetch real backend & PyTorch model health
  getHealth: async () => {
    const res = await fetch(`${BASE_URL}/health`);
    if (!res.ok) {
      throw new Error(`Backend health check failed (${res.status})`);
    }
    return await res.json();
  },

  // POST /auth/login & GET /auth/me — real JWT auth & role check
  login: async (email, password) => {
    const formData = new URLSearchParams();
    formData.append('email', email);
    formData.append('password', password);

    const response = await fetch(`${BASE_URL}/auth/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body: formData.toString()
    });

    if (!response.ok) {
      const errText = await response.text();
      throw new Error(`Login failed (${response.status}): ${errText}`);
    }

    const data = await response.json();
    const token = data.access_token;

    // Verify admin role via GET /auth/me
    const meResponse = await fetch(`${BASE_URL}/auth/me`, {
      headers: { 'Authorization': `Bearer ${token}` }
    });

    let user = { id: data.user_id, email: data.email, role: data.role || 'admin', full_name: 'Admin User' };
    if (meResponse.ok) {
      user = await meResponse.json();
    }

    if (user.role !== 'admin') {
      throw new Error('Unauthorized: Account role is not admin.');
    }

    api.setAuth(token, user);
    return { success: true, user, token };
  },

  // POST /predict — real AI model inference endpoint
  predict: async (imageFile, clinicalData = {}, redFlags = {}) => {
    if (!imageFile) {
      throw new Error("An image file is required for model prediction.");
    }

    const formData = new FormData();
    formData.append('image', imageFile);

    // Attach clinical fields per FastAPI ClinicalMetadata schema
    if (clinicalData.age) formData.append('age', String(clinicalData.age));
    if (clinicalData.sex) formData.append('sex', clinicalData.sex);
    if (clinicalData.anatom_site) formData.append('anatom_site', clinicalData.anatom_site);
    if (clinicalData.fitzpatrick) formData.append('fitspatrick', String(clinicalData.fitzpatrick));
    if (clinicalData.itch !== undefined) formData.append('itch', clinicalData.itch ? 'True' : 'False');
    if (clinicalData.grew !== undefined) formData.append('grew', clinicalData.grew ? 'True' : 'False');
    if (clinicalData.changed !== undefined) formData.append('changed', clinicalData.changed ? 'True' : 'False');
    if (clinicalData.hurt !== undefined) formData.append('hurt', clinicalData.hurt ? 'True' : 'False');
    if (clinicalData.bleed !== undefined) formData.append('bleed', clinicalData.bleed ? 'True' : 'False');
    if (clinicalData.elevated !== undefined) formData.append('elevation', clinicalData.elevated ? 'True' : 'False');

    // Attach red flag boolean inputs
    Object.entries(redFlags).forEach(([k, v]) => {
      if (v) formData.append(k, 'true');
    });

    const token = api.getToken();
    const headers = token ? { 'Authorization': `Bearer ${token}` } : {};

    const response = await fetch(`${BASE_URL}/predict`, {
      method: 'POST',
      headers,
      body: formData
    });

    if (!response.ok) {
      const errText = await response.text();
      throw new Error(`Model prediction error (${response.status}): ${errText}`);
    }

    const result = await response.json();
    return result;
  },

  // POST /doctor-review — real doctor review submission
  submitDoctorReview: async (reviewData) => {
    const token = api.getToken();
    const res = await fetch(`${BASE_URL}/doctor-review`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${token}`
      },
      body: JSON.stringify(reviewData)
    });

    if (!res.ok) {
      const errText = await res.text();
      throw new Error(`Failed to submit doctor review (${res.status}): ${errText}`);
    }
    return await res.json();
  },

  // GET /patients/{patient_id}/history — fetch real patient case timeline
  getPatientHistory: async (patientId) => {
    const token = api.getToken();
    const res = await fetch(`${BASE_URL}/patients/${patientId}/history`, {
      headers: { 'Authorization': `Bearer ${token}` }
    });

    if (!res.ok) {
      const errText = await res.text();
      throw new Error(`Failed to fetch patient history (${res.status}): ${errText}`);
    }

    return await res.json();
  },

  // GET /predictions/{lesion_case_id} — fetch real stored prediction
  getPrediction: async (caseId) => {
    const token = api.getToken();
    const res = await fetch(`${BASE_URL}/predictions/${caseId}`, {
      headers: { 'Authorization': `Bearer ${token}` }
    });

    if (!res.ok) {
      const errText = await res.text();
      throw new Error(`Failed to fetch prediction (${res.status}): ${errText}`);
    }

    return await res.json();
  }
};
