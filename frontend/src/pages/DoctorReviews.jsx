import React, { useState } from 'react';
import { ClipboardCheck, CheckCircle2, AlertCircle, Send } from 'lucide-react';
import { api } from '../services/api';

export default function DoctorReviews() {
  const [lesionCaseId, setLesionCaseId] = useState('');
  const [doctorId, setDoctorId] = useState('');
  const [doctorVerdict, setDoctorVerdict] = useState('Melanoma');
  const [agreeWithAi, setAgreeWithAi] = useState(true);
  const [confirmedDiagnosis, setConfirmedDiagnosis] = useState('MEL');
  const [severity, setSeverity] = useState('urgent');
  const [recommendedAction, setRecommendedAction] = useState('Excision biopsy scheduled');
  const [notes, setNotes] = useState('');

  const [submitting, setSubmitting] = useState(false);
  const [response, setResponse] = useState(null);
  const [error, setError] = useState('');

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!lesionCaseId) {
      setError('Lesion Case ID is required.');
      return;
    }

    setSubmitting(true);
    setError('');
    setResponse(null);

    try {
      const res = await api.submitDoctorReview({
        lesion_case_id: lesionCaseId,
        doctor_id: doctorId || 'doc-123',
        doctor_verdict: doctorVerdict,
        agree_with_ai: agreeWithAi,
        confirmed_diagnosis: confirmedDiagnosis,
        severity: severity,
        recommended_action: recommendedAction,
        notes: notes
      });
      setResponse(res);
    } catch (err) {
      setError(err.message || 'Error submitting doctor review.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div>
      <div style={{ marginBottom: '24px' }}>
        <h1 className="page-title">📋 Submit Doctor Review</h1>
        <p className="text-muted" style={{ fontSize: '13px', marginTop: '2px' }}>
          Submit physician evaluation and ground-truth diagnosis directly to backend `POST http://localhost:8000/doctor-review`.
        </p>
      </div>

      {error && (
        <div style={{ padding: '12px 16px', borderRadius: '8px', backgroundColor: 'var(--risk-urgent-bg)', color: 'var(--risk-urgent)', marginBottom: '20px', display: 'flex', alignItems: 'center', gap: '8px' }}>
          <AlertCircle size={18} />
          <span>{error}</span>
        </div>
      )}

      {response && (
        <div style={{ padding: '16px', borderRadius: '8px', backgroundColor: '#ECFDF5', border: '1px solid #A7F3D0', color: '#047857', marginBottom: '20px' }}>
          <div style={{ fontWeight: '700', fontSize: '15px', marginBottom: '4px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <CheckCircle2 size={18} />
            Review Submitted Successfully to Backend Database!
          </div>
          <pre style={{ fontSize: '12px', background: 'rgba(255,255,255,0.6)', padding: '10px', borderRadius: '4px', marginTop: '8px' }}>
            {JSON.stringify(response, null, 2)}
          </pre>
        </div>
      )}

      <div className="card" style={{ maxWidth: '680px' }}>
        <form onSubmit={handleSubmit}>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '16px', marginBottom: '16px' }}>
            <div>
              <label className="label-caps" style={{ display: 'block', marginBottom: '6px' }}>Lesion Case ID *</label>
              <input
                type="text"
                required
                className="input-control"
                placeholder="e.g. 550e8400-e29b-41d4-a716-446655440000"
                value={lesionCaseId}
                onChange={(e) => setLesionCaseId(e.target.value)}
              />
            </div>

            <div>
              <label className="label-caps" style={{ display: 'block', marginBottom: '6px' }}>Doctor ID</label>
              <input
                type="text"
                className="input-control"
                placeholder="e.g. doc-456"
                value={doctorId}
                onChange={(e) => setDoctorId(e.target.value)}
              />
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '16px', marginBottom: '16px' }}>
            <div>
              <label className="label-caps" style={{ display: 'block', marginBottom: '6px' }}>Physician Verdict</label>
              <input
                type="text"
                className="input-control"
                placeholder="e.g. Melanoma"
                value={doctorVerdict}
                onChange={(e) => setDoctorVerdict(e.target.value)}
              />
            </div>

            <div>
              <label className="label-caps" style={{ display: 'block', marginBottom: '6px' }}>Confirmed Code (Diagnosis)</label>
              <select className="select-control" value={confirmedDiagnosis} onChange={(e) => setConfirmedDiagnosis(e.target.value)}>
                <option value="MEL">MEL (Melanoma)</option>
                <option value="NV">NV (Melanocytic Nevus)</option>
                <option value="BCC">BCC (Basal Cell Carcinoma)</option>
                <option value="AK">AK (Actinic Keratosis)</option>
                <option value="BKL">BKL (Benign Keratosis)</option>
                <option value="SCC">SCC (Squamous Cell Carcinoma)</option>
                <option value="DF">DF (Dermatofibroma)</option>
                <option value="VASC">VASC (Vascular Lesion)</option>
              </select>
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '16px', marginBottom: '16px' }}>
            <div>
              <label className="label-caps" style={{ display: 'block', marginBottom: '6px' }}>Severity Level</label>
              <select className="select-control" value={severity} onChange={(e) => setSeverity(e.target.value)}>
                <option value="low">low</option>
                <option value="moderate">moderate</option>
                <option value="high">high</option>
                <option value="urgent">urgent</option>
              </select>
            </div>

            <div>
              <label className="label-caps" style={{ display: 'block', marginBottom: '6px' }}>Agree with AI Prediction?</label>
              <select className="select-control" value={agreeWithAi ? 'true' : 'false'} onChange={(e) => setAgreeWithAi(e.target.value === 'true')}>
                <option value="true">✅ Yes — Agree</option>
                <option value="false">❌ No — Disagree</option>
              </select>
            </div>
          </div>

          <div style={{ marginBottom: '16px' }}>
            <label className="label-caps" style={{ display: 'block', marginBottom: '6px' }}>Recommended Clinical Action</label>
            <input
              type="text"
              className="input-control"
              placeholder="e.g. Excision surgery scheduled"
              value={recommendedAction}
              onChange={(e) => setRecommendedAction(e.target.value)}
            />
          </div>

          <div style={{ marginBottom: '20px' }}>
            <label className="label-caps" style={{ display: 'block', marginBottom: '6px' }}>Doctor Clinical Notes</label>
            <textarea
              className="input-control"
              rows={3}
              placeholder="Enter dermoscopic findings and observations..."
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
            />
          </div>

          <button
            type="submit"
            disabled={submitting}
            className="btn btn-primary"
            style={{ width: '100%', padding: '12px', fontSize: '15px', fontWeight: '600' }}
          >
            {submitting ? 'Submitting Review...' : 'Submit Review to Backend API'}
          </button>
        </form>
      </div>
    </div>
  );
}
