import React from 'react';
import { BarChart3, PieChart, TrendingUp, ShieldCheck } from 'lucide-react';
import { MOCK_STATS } from '../mockData';

export default function Analytics() {
  const classDist = MOCK_STATS.class_distribution;
  const maxClassVal = Math.max(...Object.values(classDist));

  return (
    <div>
      {/* Title */}
      <div style={{ marginBottom: '24px' }}>
        <h1 className="page-title">System Analytics & Model Performance</h1>
        <p className="text-muted" style={{ fontSize: '13px', marginTop: '2px' }}>
          Diagnostic analytics, class distributions, model confidence metrics, and submission trends.
        </p>
      </div>

      {/* Analytics Grid */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '20px', marginBottom: '24px' }}>
        {/* 1. Prediction Class Distribution */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">1. Prediction Class Distribution</h3>
            <span className="text-muted" style={{ fontSize: '12px' }}>All 8 classes</span>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
            {Object.entries(classDist).map(([cls, count]) => {
              const pct = ((count / maxClassVal) * 100).toFixed(0);
              return (
                <div key={cls}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px', fontWeight: '600', marginBottom: '2px' }}>
                    <span>{cls}</span>
                    <span>{count} cases ({pct}%)</span>
                  </div>
                  <div className="progress-bar-bg">
                    <div
                      className="progress-bar-fill"
                      style={{
                        width: `${pct}%`,
                        backgroundColor: cls === 'MEL' ? 'var(--risk-urgent)' : cls === 'BCC' ? 'var(--risk-high)' : 'var(--primary)'
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* 2. Model Confidence Distribution Histogram */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">2. Model Confidence Score Buckets</h3>
            <span className="text-muted" style={{ fontSize: '12px' }}>Histogram</span>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '12px', marginTop: '10px' }}>
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px', marginBottom: '4px' }}>
                <span>80% – 100% (High Confidence)</span>
                <span style={{ fontWeight: '600' }}>214 cases (67%)</span>
              </div>
              <div className="progress-bar-bg"><div className="progress-bar-fill" style={{ width: '67%', backgroundColor: 'var(--risk-low)' }} /></div>
            </div>
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px', marginBottom: '4px' }}>
                <span>60% – 80% (Moderate Confidence)</span>
                <span style={{ fontWeight: '600' }}>72 cases (23%)</span>
              </div>
              <div className="progress-bar-bg"><div className="progress-bar-fill" style={{ width: '23%', backgroundColor: 'var(--primary)' }} /></div>
            </div>
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px', marginBottom: '4px' }}>
                <span>40% – 60% (Low Confidence)</span>
                <span style={{ fontWeight: '600' }}>22 cases (7%)</span>
              </div>
              <div className="progress-bar-bg"><div className="progress-bar-fill" style={{ width: '7%', backgroundColor: 'var(--risk-high)' }} /></div>
            </div>
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px', marginBottom: '4px' }}>
                <span>0% – 40% (Uncertain)</span>
                <span style={{ fontWeight: '600' }}>10 cases (3%)</span>
              </div>
              <div className="progress-bar-bg"><div className="progress-bar-fill" style={{ width: '3%', backgroundColor: 'var(--risk-uncertain)' }} /></div>
            </div>
          </div>
        </div>
      </div>

      {/* Mode Usage & Red Flag Trends */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '20px' }}>
        {/* 3. Mode Usage Breakdown */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">3. Model Mode Usage</h3>
            <span className="text-muted" style={{ fontSize: '12px' }}>Feature input type</span>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '12px', textAlign: 'center' }}>
            <div style={{ padding: '16px', background: 'var(--surface-alt)', borderRadius: '8px' }}>
              <div className="label-caps" style={{ color: 'var(--primary)' }}>Fused Mode</div>
              <div style={{ fontSize: '24px', fontWeight: '800', margin: '4px 0' }}>82.4%</div>
              <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Image + Clinical metadata</div>
            </div>
            <div style={{ padding: '16px', background: 'var(--surface-alt)', borderRadius: '8px' }}>
              <div className="label-caps">Image Only Mode</div>
              <div style={{ fontSize: '24px', fontWeight: '800', margin: '4px 0' }}>17.6%</div>
              <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Dermoscopy image solo</div>
            </div>
          </div>
        </div>

        {/* 4. Safety Rule Red Flag Rate */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">4. Red Flag Trigger Rate</h3>
            <span className="text-muted" style={{ fontSize: '12px' }}>Safety net triggers</span>
          </div>
          <div style={{ padding: '16px', background: 'var(--risk-urgent-bg)', borderRadius: '8px', border: '1px solid rgba(220,38,38,0.2)' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <div>
                <div style={{ fontSize: '12px', color: 'var(--risk-urgent)', fontWeight: '700', textTransform: 'uppercase' }}>Red Flags Activated</div>
                <div style={{ fontSize: '24px', fontWeight: '800', color: 'var(--risk-urgent)' }}>5.3% of cases</div>
              </div>
              <ShieldCheck size={36} color="var(--risk-urgent)" />
            </div>
            <p style={{ fontSize: '12px', color: 'var(--text-primary)', marginTop: '8px' }}>
              Safety triggers override raw model probabilities whenever rapid growth or pain is reported by the patient.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
