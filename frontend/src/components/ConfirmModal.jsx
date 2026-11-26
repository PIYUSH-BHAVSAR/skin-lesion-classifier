import React from 'react';
import { AlertTriangle } from 'lucide-react';

export default function ConfirmModal({ isOpen, title, message, consequence, onConfirm, onCancel, confirmText = "Delete" }) {
  if (!isOpen) return null;

  return (
    <div className="modal-backdrop">
      <div className="modal-content" style={{ width: '440px' }}>
        <div style={{ display: 'flex', alignItems: 'flex-start', gap: '14px', marginBottom: '16px' }}>
          <div style={{
            width: '40px',
            height: '40px',
            borderRadius: '8px',
            backgroundColor: 'var(--risk-urgent-bg)',
            display: 'flex',
            alignItems: 'center',
            justify: 'center',
            flexShrink: 0
          }}>
            <AlertTriangle size={22} color="var(--risk-urgent)" />
          </div>
          <div>
            <h3 style={{ fontSize: '16px', fontWeight: '700', color: 'var(--text-primary)' }}>
              {title}
            </h3>
            <p style={{ fontSize: '13px', color: 'var(--text-muted)', marginTop: '4px' }}>
              {message}
            </p>
          </div>
        </div>

        {consequence && (
          <div style={{
            padding: '12px 14px',
            borderRadius: '6px',
            backgroundColor: '#FFF5F5',
            border: '1px solid rgba(220, 38, 38, 0.2)',
            color: '#991B1B',
            fontSize: '12px',
            marginBottom: '20px',
            lineHeight: 1.5
          }}>
            <strong>Impact notice:</strong> {consequence}
          </div>
        )}

        <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '10px' }}>
          <button
            onClick={onCancel}
            autoFocus
            className="btn btn-secondary"
          >
            Cancel
          </button>
          <button
            onClick={onConfirm}
            className="btn btn-danger"
          >
            {confirmText}
          </button>
        </div>
      </div>
    </div>
  );
}
