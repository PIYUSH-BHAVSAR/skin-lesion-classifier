import React from 'react';
import { Shield, LogOut, Activity } from 'lucide-react';

export default function TopBar({ activeTab, user, onLogout, health }) {
  const titles = {
    playground: "Model Test Playground — Real AI Inference",
    review: "Doctor Review Submission — Live API",
    history: "Patient History Lookup — Supabase Query",
    health: "Backend System & Model Status"
  };

  return (
    <header className="topbar">
      {/* Title & Live Status */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
        <span style={{ fontSize: '15px', fontWeight: '700', color: 'var(--text-primary)' }}>
          {titles[activeTab] || "Admin Console"}
        </span>
        <span style={{
          display: 'inline-flex',
          alignItems: 'center',
          gap: '6px',
          padding: '4px 10px',
          borderRadius: '12px',
          backgroundColor: health?.status === 'ok' ? '#ECFDF5' : '#FEF2F2',
          color: health?.status === 'ok' ? '#047857' : '#991B1B',
          fontSize: '11px',
          fontWeight: '700'
        }}>
          <Activity size={12} />
          {health?.status === 'ok' ? `API Online (${health?.device})` : 'API Connection Warning'}
        </span>
      </div>

      {/* Admin Info & Logout */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <div style={{
            width: '32px',
            height: '32px',
            borderRadius: '50%',
            backgroundColor: 'var(--surface-alt)',
            border: '1px solid var(--border)',
            display: 'flex',
            alignItems: 'center',
            justify: 'center'
          }}>
            <Shield size={16} color="var(--primary)" />
          </div>
          <div>
            <div style={{ fontSize: '13px', fontWeight: '600', color: 'var(--text-primary)' }}>
              {user?.full_name || user?.email || 'Admin'}
            </div>
            <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
              role: admin
            </div>
          </div>
        </div>

        <button
          onClick={onLogout}
          className="btn btn-secondary btn-sm"
        >
          <LogOut size={14} />
          Logout
        </button>
      </div>
    </header>
  );
}
