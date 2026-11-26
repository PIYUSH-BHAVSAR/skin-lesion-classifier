import React from 'react';
import { Users, FolderKanban, CheckCircle2, AlertOctagon, TrendingUp, ArrowRight } from 'lucide-react';

export default function Dashboard({ stats, cases, onSelectCase, onNavigate }) {
  const recent10 = cases.slice(0, 10);

  return (
    <div>
      {/* Page Title */}
      <div style={{ marginBottom: '24px' }}>
        <h1 className="page-title">System Overview Dashboard</h1>
        <p className="text-muted" style={{ fontSize: '13px', marginTop: '2px' }}>
          Real-time clinical metrics, model status, and recent lesion case activity.
        </p>
      </div>

      {/* 4 Stat Cards (per ui.md §4.1) */}
      <div className="stat-grid">
        <div className="stat-card">
          <div className="label-caps">Total Users</div>
          <div className="stat-metric">{stats.total_users}</div>
          <div className="stat-delta positive">
            <TrendingUp size={14} />
            +{stats.users_today} today
          </div>
        </div>

        <div className="stat-card">
          <div className="label-caps">Lesion Cases</div>
          <div className="stat-metric">{stats.total_cases}</div>
          <div className="stat-delta positive">
            <TrendingUp size={14} />
            +{stats.cases_today} today
          </div>
        </div>

        <div className="stat-card">
          <div className="label-caps">Reviewed Cases</div>
          <div className="stat-metric">{stats.reviewed_cases}</div>
          <div className="stat-delta positive">
            <CheckCircle2 size={14} />
            {stats.review_rate_pct}% reviewed
          </div>
        </div>

        <div className="stat-card">
          <div className="label-caps">Red Flags Triggered</div>
          <div className="stat-metric">{stats.red_flags_count}</div>
          <div className="stat-delta negative">
            <AlertOctagon size={14} />
            {stats.red_flags_pct}% of total cases
          </div>
        </div>
      </div>

      {/* Status & Risk Visual Distributions */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '20px', marginBottom: '24px' }}>
        {/* Cases by Status Card */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Cases by Status</h3>
            <span className="text-muted" style={{ fontSize: '12px' }}>Workflow state</span>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px', marginBottom: '4px' }}>
                <span>Reviewed</span>
                <span style={{ fontWeight: '600' }}>{stats.status_counts.reviewed} (63%)</span>
              </div>
              <div className="progress-bar-bg">
                <div className="progress-bar-fill" style={{ width: '63%', backgroundColor: '#10B981' }} />
              </div>
            </div>
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px', marginBottom: '4px' }}>
                <span>Processed (Awaiting Doctor)</span>
                <span style={{ fontWeight: '600' }}>{stats.status_counts.processed} (32%)</span>
              </div>
              <div className="progress-bar-bg">
                <div className="progress-bar-fill" style={{ width: '32%', backgroundColor: 'var(--primary)' }} />
              </div>
            </div>
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px', marginBottom: '4px' }}>
                <span>Pending AI Prediction</span>
                <span style={{ fontWeight: '600' }}>{stats.status_counts.pending} (5%)</span>
              </div>
              <div className="progress-bar-bg">
                <div className="progress-bar-fill" style={{ width: '5%', backgroundColor: '#94A3B8' }} />
              </div>
            </div>
          </div>
        </div>

        {/* Risk Category Distribution */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Risk Distribution</h3>
            <span className="text-muted" style={{ fontSize: '12px' }}>Clinical Severity</span>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px', marginBottom: '4px' }}>
                <span style={{ color: 'var(--risk-urgent)', fontWeight: '600' }}>🔴 Urgent Referral</span>
                <span style={{ fontWeight: '600' }}>{stats.risk_counts['Urgent Referral']}</span>
              </div>
              <div className="progress-bar-bg">
                <div className="progress-bar-fill" style={{ width: '15%', backgroundColor: 'var(--risk-urgent)' }} />
              </div>
            </div>
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px', marginBottom: '4px' }}>
                <span style={{ color: 'var(--risk-high)', fontWeight: '600' }}>🟠 High Risk</span>
                <span style={{ fontWeight: '600' }}>{stats.risk_counts['High Risk']}</span>
              </div>
              <div className="progress-bar-bg">
                <div className="progress-bar-fill" style={{ width: '30%', backgroundColor: 'var(--risk-high)' }} />
              </div>
            </div>
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px', marginBottom: '4px' }}>
                <span style={{ color: 'var(--risk-low)', fontWeight: '600' }}>🟢 Low Risk / Benign</span>
                <span style={{ fontWeight: '600' }}>{stats.risk_counts['Low Risk']}</span>
              </div>
              <div className="progress-bar-bg">
                <div className="progress-bar-fill" style={{ width: '55%', backgroundColor: 'var(--risk-low)' }} />
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Recent Cases Preview Table */}
      <div className="card" style={{ padding: '0', overflow: 'hidden' }}>
        <div style={{ padding: '16px 20px', borderBottom: '1px solid var(--border)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <h3 className="card-title">Recent Cases (Latest Activity)</h3>
          <button onClick={() => onNavigate('cases')} className="btn btn-secondary btn-sm">
            View All Cases
            <ArrowRight size={14} />
          </button>
        </div>

        <table className="data-table">
          <thead>
            <tr>
              <th>Case ID</th>
              <th>Patient Name</th>
              <th>Anatomical Site</th>
              <th>Submitted At</th>
              <th>Status</th>
              <th>Risk Category</th>
            </tr>
          </thead>
          <tbody>
            {recent10.map((c) => (
              <tr key={c.case_id} onClick={() => onSelectCase(c)}>
                <td style={{ fontFamily: 'JetBrains Mono', fontWeight: '500' }}>{c.case_id}</td>
                <td>{c.patient_name}</td>
                <td>{c.anatom_site}</td>
                <td>{c.submitted_at}</td>
                <td>
                  <span className={`badge badge-status-${c.status}`}>{c.status}</span>
                </td>
                <td>
                  <span className={`badge ${
                    c.risk_category?.includes('Urgent') ? 'badge-risk-urgent' :
                    c.risk_category?.includes('High') ? 'badge-risk-high' : 'badge-risk-low'
                  }`}>
                    {c.risk_category || 'Uncertain'}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
