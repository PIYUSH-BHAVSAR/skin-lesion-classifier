import React, { useEffect } from 'react';
import { X, AlertTriangle, CheckCircle, FileText, Activity } from 'lucide-react';

export default function SlideOver({ isOpen, onClose, caseData, userData }) {
  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') onClose();
    };
    if (isOpen) {
      window.addEventListener('keydown', handleKeyDown);
    }
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  return (
    <>
      <div className="slideover-backdrop" onClick={onClose} />
      <div className="slideover-panel">
        {/* Panel Header */}
        <div style={{
          padding: '20px 24px',
          borderBottom: '1px solid var(--border)',
          display: 'flex',
          alignItems: 'center',
          justify: 'space-between',
          backgroundColor: 'var(--surface)'
        }}>
          <div>
            <h3 style={{ fontSize: '18px', fontWeight: '700', color: 'var(--text-primary)' }}>
              {caseData ? `Case Detail: ${caseData.case_id}` : `User Profile: ${userData?.full_name || userData?.email}`}
            </h3>
            <span className="text-muted" style={{ fontSize: '12px' }}>
              {caseData ? `Submitted ${caseData.submitted_at}` : `UID: ${userData?.id}`}
            </span>
          </div>
          <button onClick={onClose} className="btn-icon">
            <X size={20} />
          </button>
        </div>

        {/* Panel Content Body */}
        <div style={{ padding: '24px', flex: 1, overflowY: 'auto' }}>
          {caseData ? (
            <div>
              {/* Risk Status Banner */}
              <div className={`risk-banner ${caseData.risk_category?.toLowerCase().includes('urgent') ? 'urgent' : caseData.risk_category?.toLowerCase().includes('high') ? 'high' : 'low'}`}>
                <div>
                  <div style={{ fontSize: '12px', textTransform: 'uppercase', letterSpacing: '0.04em', opacity: 0.9 }}>
                    AI Risk Classification
                  </div>
                  <div style={{ fontSize: '18px', fontWeight: '700' }}>
                    {caseData.risk_category || 'Uncertain'}
                  </div>
                </div>
                {caseData.prediction && (
                  <div style={{ textAlign: 'right' }}>
                    <div style={{ fontSize: '12px', opacity: 0.9 }}>Model Confidence</div>
                    <div style={{ fontSize: '18px', fontWeight: '700' }}>
                      {(caseData.prediction.confidence * 100).toFixed(1)}%
                    </div>
                  </div>
                )}
              </div>

              {/* Side-by-side Image & GradCAM (per ui.md §5.2) */}
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '16px', marginBottom: '24px' }}>
                <div style={{ border: '1px solid var(--border)', borderRadius: '8px', padding: '12px', backgroundColor: 'var(--surface)' }}>
                  <div className="label-caps" style={{ marginBottom: '8px' }}>Original Image</div>
                  <img
                    src={caseData.image_url}
                    alt="Original lesion"
                    style={{ width: '100%', height: '180px', objectFit: 'cover', borderRadius: '6px' }}
                  />
                  <div className="text-muted" style={{ fontSize: '11px', marginTop: '6px', textAlign: 'center' }}>
                    Site: {caseData.anatom_site || 'Unspecified'}
                  </div>
                </div>

                <div style={{ border: '1px solid var(--border)', borderRadius: '8px', padding: '12px', backgroundColor: 'var(--surface)' }}>
                  <div className="label-caps" style={{ marginBottom: '8px' }}>Grad-CAM Heatmap</div>
                  {caseData.gradcam_url ? (
                    <img
                      src={caseData.gradcam_url}
                      alt="GradCAM heatmap"
                      style={{ width: '100%', height: '180px', objectFit: 'cover', borderRadius: '6px' }}
                    />
                  ) : (
                    <div style={{ height: '180px', display: 'flex', alignItems: 'center', justifyContent: 'center', backgroundColor: '#F1F5F9', color: 'var(--text-muted)', fontSize: '12px' }}>
                      Heatmap Pending
                    </div>
                  )}
                  <div className="text-muted" style={{ fontSize: '11px', marginTop: '6px', textAlign: 'center' }}>
                    Neural Attention Layer
                  </div>
                </div>
              </div>

              {/* Patient Info Card */}
              <div className="card" style={{ padding: '16px', marginBottom: '20px' }}>
                <h4 style={{ fontSize: '14px', fontWeight: '600', marginBottom: '12px', display: 'flex', alignItems: 'center', gap: '6px' }}>
                  <FileText size={16} color="var(--primary)" />
                  Patient Record
                </h4>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '12px', fontSize: '13px' }}>
                  <div><strong>Name:</strong> {caseData.patient_name}</div>
                  <div><strong>Email:</strong> {caseData.patient_email}</div>
                  <div><strong>Anatomical Site:</strong> {caseData.anatom_site}</div>
                  <div><strong>Status:</strong> <span className={`badge badge-status-${caseData.status}`}>{caseData.status}</span></div>
                </div>
              </div>

              {/* Prediction & ABCD Scores */}
              {caseData.prediction && (
                <div className="card" style={{ padding: '16px', marginBottom: '20px' }}>
                  <h4 style={{ fontSize: '14px', fontWeight: '600', marginBottom: '12px', display: 'flex', alignItems: 'center', gap: '6px' }}>
                    <Activity size={16} color="var(--primary)" />
                    ABCD Dermoscopy Breakdown
                  </h4>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '8px', textAlign: 'center', marginBottom: '12px' }}>
                    <div style={{ background: 'var(--surface-alt)', padding: '8px', borderRadius: '6px' }}>
                      <div className="label-caps" style={{ fontSize: '10px' }}>Asymmetry</div>
                      <div style={{ fontSize: '16px', fontWeight: '700' }}>{caseData.prediction.abcd_scores?.asymmetry}</div>
                    </div>
                    <div style={{ background: 'var(--surface-alt)', padding: '8px', borderRadius: '6px' }}>
                      <div className="label-caps" style={{ fontSize: '10px' }}>Border</div>
                      <div style={{ fontSize: '16px', fontWeight: '700' }}>{caseData.prediction.abcd_scores?.border}</div>
                    </div>
                    <div style={{ background: 'var(--surface-alt)', padding: '8px', borderRadius: '6px' }}>
                      <div className="label-caps" style={{ fontSize: '10px' }}>Color</div>
                      <div style={{ fontSize: '16px', fontWeight: '700' }}>{caseData.prediction.abcd_scores?.color}</div>
                    </div>
                    <div style={{ background: 'var(--surface-alt)', padding: '8px', borderRadius: '6px' }}>
                      <div className="label-caps" style={{ fontSize: '10px' }}>Diameter</div>
                      <div style={{ fontSize: '16px', fontWeight: '700' }}>{caseData.prediction.abcd_scores?.diameter}</div>
                    </div>
                  </div>
                  <div style={{ fontSize: '13px', display: 'flex', justifyContent: 'space-between', borderTop: '1px solid var(--border)', paddingTop: '10px' }}>
                    <span><strong>TDS Score:</strong> {caseData.prediction.abcd_scores?.tds}</span>
                    <span style={{ fontWeight: '600', color: caseData.prediction.abcd_scores?.tds > 5.45 ? 'var(--risk-urgent)' : 'var(--risk-low)' }}>
                      {caseData.prediction.abcd_scores?.status}
                    </span>
                  </div>
                </div>
              )}

              {/* Doctor Review Verdict */}
              <div className="card" style={{ padding: '16px' }}>
                <h4 style={{ fontSize: '14px', fontWeight: '600', marginBottom: '12px' }}>Doctor Verdict & Case Notes</h4>
                {caseData.doctor_review ? (
                  <div style={{ fontSize: '13px', lineHeight: 1.6 }}>
                    <div><strong>Reviewing Physician:</strong> {caseData.doctor_review.doctor_name}</div>
                    <div><strong>Verdict:</strong> {caseData.doctor_review.verdict} ({caseData.doctor_review.confirmed_diagnosis})</div>
                    <div><strong>AI Agreement:</strong> {caseData.doctor_review.agree_with_ai ? '✅ Doctor agreed with AI prediction' : '❌ Doctor disagreed with AI prediction'}</div>
                    <div><strong>Clinical Action:</strong> {caseData.doctor_review.action}</div>
                    <div style={{ marginTop: '8px', padding: '10px', background: 'var(--surface-alt)', borderRadius: '6px', fontStyle: 'italic' }}>
                      "{caseData.doctor_review.notes}"
                    </div>
                  </div>
                ) : (
                  <div className="text-muted" style={{ fontSize: '13px' }}>
                    No doctor review has been logged for this case yet.
                  </div>
                )}
              </div>
            </div>
          ) : userData ? (
            <div>
              {/* User details */}
              <div className="card" style={{ padding: '20px' }}>
                <div style={{ fontSize: '14px', marginBottom: '12px' }}>
                  <strong>Email:</strong> {userData.email}
                </div>
                <div style={{ fontSize: '14px', marginBottom: '12px' }}>
                  <strong>Full Name:</strong> {userData.full_name || 'N/A'}
                </div>
                <div style={{ fontSize: '14px', marginBottom: '12px' }}>
                  <strong>Role:</strong> <span className={`badge badge-role-${userData.role}`}>{userData.role}</span>
                </div>
                <div style={{ fontSize: '14px', marginBottom: '12px' }}>
                  <strong>Email Verified:</strong> {userData.confirmed ? '✅ Verified' : '⚠️ Pending Confirmation'}
                </div>
                <div style={{ fontSize: '14px' }}>
                  <strong>Created At:</strong> {userData.created_at}
                </div>
              </div>
            </div>
          ) : null}
        </div>
      </div>
    </>
  );
}
