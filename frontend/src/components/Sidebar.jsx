import React from 'react';
import { Bot, ClipboardCheck, History, Activity, Stethoscope } from 'lucide-react';

export default function Sidebar({ activeTab, setActiveTab }) {
  const navItems = [
    { id: "playground", label: "Model Playground", icon: Bot, desc: "Inference & Grad-CAM" },
    { id: "review", label: "Submit Doctor Review", icon: ClipboardCheck, desc: "Log Physician Verdict" },
    { id: "history", label: "Patient History Lookup", icon: History, desc: "Fetch Patient Timeline" },
    { id: "health", label: "Backend System Status", icon: Activity, desc: "PyTorch & DB Health" }
  ];

  return (
    <aside className="sidebar">
      {/* Brand Header */}
      <div style={{ padding: '20px 24px', borderBottom: '1px solid rgba(216, 236, 234, 0.15)', display: 'flex', alignItems: 'center', gap: '12px' }}>
        <div style={{ width: '36px', height: '36px', borderRadius: '8px', backgroundColor: 'var(--primary)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
          <Stethoscope size={22} color="#FFFFFF" />
        </div>
        <div>
          <h2 style={{ fontSize: '16px', fontWeight: '700', color: '#FFFFFF', lineHeight: 1.2 }}>SkinAI Admin</h2>
          <span style={{ fontSize: '11px', color: 'var(--accent)', textTransform: 'uppercase', letterSpacing: '0.05em', fontWeight: '600' }}>Live API Console</span>
        </div>
      </div>

      {/* Nav Menu */}
      <nav style={{ padding: '20px 12px', flex: 1 }}>
        <div style={{ padding: '0 12px 10px 12px', fontSize: '11px', fontWeight: '600', color: 'var(--accent)', letterSpacing: '0.06em', textTransform: 'uppercase' }}>
          Real Backend Tools
        </div>

        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              onClick={() => setActiveTab(item.id)}
              style={{
                width: '100%',
                display: 'flex',
                alignItems: 'center',
                gap: '12px',
                padding: '12px 14px',
                marginBottom: '6px',
                borderRadius: '6px',
                border: 'none',
                backgroundColor: isActive ? 'var(--surface-alt)' : 'transparent',
                color: isActive ? 'var(--primary-dark)' : '#E2E8F0',
                borderLeft: isActive ? '3px solid var(--primary)' : '3px solid transparent',
                cursor: 'pointer',
                textAlign: 'left',
                transition: 'all 0.15s ease'
              }}
            >
              <Icon size={20} color={isActive ? 'var(--primary)' : '#94A3B8'} />
              <div>
                <div style={{ fontSize: '13px', fontWeight: isActive ? '700' : '500' }}>
                  {item.label}
                </div>
                <div style={{ fontSize: '11px', color: isActive ? 'var(--text-muted)' : '#64748B' }}>
                  {item.desc}
                </div>
              </div>
            </button>
          );
        })}
      </nav>

      {/* Footer Info */}
      <div style={{ padding: '16px 20px', borderTop: '1px solid rgba(216, 236, 234, 0.15)', fontSize: '11px', color: '#94A3B8' }}>
        <div style={{ fontWeight: '600', color: '#E2E8F0' }}>Target: http://localhost:8000</div>
        <div>No mock data • 100% Real API</div>
      </div>
    </aside>
  );
}
