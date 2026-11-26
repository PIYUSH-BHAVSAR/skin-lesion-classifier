import React from 'react';
import { ShieldAlert, Clock } from 'lucide-react';

export default function AuditLog({ logs }) {
  const dateGroups = Array.from(new Set(logs.map(l => l.date_group)));

  return (
    <div>
      {/* Title */}
      <div style={{ marginBottom: '24px' }}>
        <h1 className="page-title">System Audit & Activity Feed</h1>
        <p className="text-muted" style={{ fontSize: '13px', marginTop: '2px' }}>
          Real-time reverse-chronological log of system actions, case submissions, predictions, and doctor reviews.
        </p>
      </div>

      {/* Activity Timeline */}
      <div className="card" style={{ padding: '24px' }}>
        {dateGroups.map(group => {
          const groupLogs = logs.filter(l => l.date_group === group);
          return (
            <div key={group} style={{ marginBottom: '24px' }}>
              <div style={{
                fontSize: '12px',
                fontWeight: '700',
                textTransform: 'uppercase',
                letterSpacing: '0.05em',
                color: 'var(--primary)',
                paddingBottom: '8px',
                borderBottom: '2px solid var(--surface-alt)',
                marginBottom: '12px'
              }}>
                {group}
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                {groupLogs.map(log => (
                  <div
                    key={log.id}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justify: 'space-between',
                      padding: '12px 16px',
                      backgroundColor: 'var(--surface-alt)',
                      borderRadius: '6px',
                      border: '1px solid var(--border)'
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
                      <span style={{ fontSize: '20px' }}>{log.icon}</span>
                      <div>
                        <div style={{ fontSize: '13px', fontWeight: '600', color: 'var(--text-primary)' }}>
                          {log.text}
                        </div>
                        <span className="text-muted" style={{ fontSize: '11px' }}>
                          Event type: {log.type}
                        </span>
                      </div>
                    </div>

                    <div style={{ display: 'flex', alignItems: 'center', gap: '4px', fontSize: '12px', color: 'var(--text-muted)' }} title={log.time}>
                      <Clock size={14} />
                      {log.time}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
