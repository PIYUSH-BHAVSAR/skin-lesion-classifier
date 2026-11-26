import React, { useState, useEffect } from 'react';
import { Activity, Cpu, Database, Server, RefreshCw, CheckCircle2, AlertCircle } from 'lucide-react';
import { api } from '../services/api';

export default function SystemStatus({ health, onRefreshHealth }) {
  const [refreshing, setRefreshing] = useState(false);

  const handleRefresh = async () => {
    setRefreshing(true);
    await onRefreshHealth();
    setRefreshing(false);
  };

  return (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '24px' }}>
        <div>
          <h1 className="page-title">⚡ Backend System & Model Status</h1>
          <p className="text-muted" style={{ fontSize: '13px', marginTop: '2px' }}>
            Live status of PyTorch inference engine, execution device, and Supabase database on `http://localhost:8000/health`.
          </p>
        </div>

        <button onClick={handleRefresh} disabled={refreshing} className="btn btn-secondary">
          <RefreshCw size={16} className={refreshing ? 'spin' : ''} style={refreshing ? { animation: 'spin 1s linear infinite' } : {}} />
          Refresh Status
        </button>
      </div>

      {/* Status Grid */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '20px', marginBottom: '24px' }}>
        {/* API Server Card */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">FastAPI Server</h3>
            <Server size={18} color="var(--primary)" />
          </div>
          <div style={{ fontSize: '24px', fontWeight: '800', color: health?.status === 'ok' ? 'var(--risk-low)' : 'var(--risk-urgent)', marginBottom: '4px' }}>
            {health?.status === 'ok' ? 'ONLINE (200 OK)' : 'OFFLINE'}
          </div>
          <div className="text-muted" style={{ fontSize: '12px' }}>
            API Version: {health?.version || '2.0.0'}
          </div>
        </div>

        {/* Execution Device */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">PyTorch Device</h3>
            <Cpu size={18} color="var(--primary)" />
          </div>
          <div style={{ fontSize: '24px', fontWeight: '800', color: 'var(--primary-dark)', marginBottom: '4px', textTransform: 'uppercase' }}>
            {health?.device || 'CUDA / CPU'}
          </div>
          <div className="text-muted" style={{ fontSize: '12px' }}>
            Hardware Acceleration Status
          </div>
        </div>

        {/* Supabase DB Connection */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Supabase Database</h3>
            <Database size={18} color="var(--primary)" />
          </div>
          <div style={{ fontSize: '24px', fontWeight: '800', color: health?.supabase === 'configured' ? 'var(--risk-low)' : 'var(--risk-high)', marginBottom: '4px' }}>
            {health?.supabase || 'Checking...'}
          </div>
          <div className="text-muted" style={{ fontSize: '12px' }}>
            PostgreSQL & Storage Layer
          </div>
        </div>
      </div>

      {/* Loaded Neural Network Models */}
      <div className="card">
        <h3 className="card-title" style={{ marginBottom: '14px' }}>Loaded PyTorch Models</h3>
        {health?.models_loaded && health.models_loaded.length > 0 ? (
          <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
            {health.models_loaded.map((m) => (
              <span key={m} className="badge badge-status-reviewed" style={{ fontSize: '13px', padding: '6px 12px' }}>
                ✅ {m}
              </span>
            ))}
          </div>
        ) : (
          <div className="text-muted" style={{ fontSize: '13px' }}>
            Inference engine will lazy-load model weights upon first `/predict` request.
          </div>
        )}
      </div>
    </div>
  );
}
