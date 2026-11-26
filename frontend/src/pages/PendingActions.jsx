import React from 'react';
import { AlertTriangle, ArrowRight, Clock, ShieldAlert } from 'lucide-react';

export default function PendingActions({ pendingItems, onNavigate }) {
  return (
    <div>
      {/* Title */}
      <div style={{ marginBottom: '24px' }}>
        <h1 className="page-title" style={{ color: '#92400E' }}>⚠️ Pending Actions & Alert Queue</h1>
        <p style={{ fontSize: '13px', color: '#B45309', marginTop: '2px' }}>
          Items requiring administrative or clinical intervention to prevent cases from falling through the cracks.
        </p>
      </div>

      {/* Pending Items List */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
        {pendingItems.map((item) => (
          <div
            key={item.id}
            style={{
              padding: '20px',
              borderRadius: '8px',
              backgroundColor: '#FFFFFF',
              border: '1px solid var(--warning-border)',
              boxShadow: '0 2px 4px rgba(217, 119, 6, 0.1)',
              display: 'flex',
              alignItems: 'center',
              justify: 'space-between',
              gap: '16px'
            }}
          >
            <div style={{ display: 'flex', alignItems: 'flex-start', gap: '14px' }}>
              <div style={{
                width: '40px',
                height: '40px',
                borderRadius: '8px',
                backgroundColor: item.severity === 'high' ? 'var(--risk-urgent-bg)' : '#FEF3C7',
                display: 'flex',
                alignItems: 'center',
                justify: 'center',
                flexShrink: 0
              }}>
                <AlertTriangle size={22} color={item.severity === 'high' ? 'var(--risk-urgent)' : '#D97706'} />
              </div>
              <div>
                <h3 style={{ fontSize: '16px', fontWeight: '700', color: 'var(--text-primary)' }}>
                  {item.title}
                </h3>
                <p style={{ fontSize: '13px', color: 'var(--text-muted)', marginTop: '4px' }}>
                  {item.desc}
                </p>
                <span className="badge" style={{ marginTop: '8px', backgroundColor: item.severity === 'high' ? 'var(--risk-urgent-bg)' : 'var(--surface-alt)', color: item.severity === 'high' ? 'var(--risk-urgent)' : 'var(--primary)' }}>
                  Priority: {item.severity.toUpperCase()}
                </span>
              </div>
            </div>

            <button
              onClick={() => onNavigate(item.target_tab)}
              className="btn btn-primary"
            >
              Resolve Action
              <ArrowRight size={16} />
            </button>
          </div>
        ))}
      </div>
    </div>
  );
}
