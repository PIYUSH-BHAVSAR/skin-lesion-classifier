import React, { useState } from 'react';
import { Search, History, AlertCircle, FileText } from 'lucide-react';
import { api } from '../services/api';

export default function PatientHistory() {
  const [patientId, setPatientId] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [historyData, setHistoryData] = useState(null);

  const handleSearch = async (e) => {
    e.preventDefault();
    if (!patientId) {
      setError('Please enter a valid Patient UUID.');
      return;
    }

    setLoading(true);
    setError('');
    setHistoryData(null);

    try {
      const data = await api.getPatientHistory(patientId);
      setHistoryData(data);
    } catch (err) {
      setError(err.message || 'Could not fetch history for this patient.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <div style={{ marginBottom: '24px' }}>
        <h1 className="page-title">📂 Patient History Lookup</h1>
        <p className="text-muted" style={{ fontSize: '13px', marginTop: '2px' }}>
          Fetch live lesion cases, predictions, and physician reviews from backend `GET http://localhost:8000/patients/{'{patient_id}'}/history`.
        </p>
      </div>

      {/* Search Bar */}
      <div className="card" style={{ maxWidth: '640px', padding: '20px', marginBottom: '24px' }}>
        <form onSubmit={handleSearch}>
          <label className="label-caps" style={{ display: 'block', marginBottom: '8px' }}>
            Patient User ID (UUID)
          </label>
          <div style={{ display: 'flex', gap: '10px' }}>
            <div style={{ flex: 1, position: 'relative' }}>
              <Search size={16} style={{ position: 'absolute', left: '12px', top: '12px', color: 'var(--text-muted)' }} />
              <input
                type="text"
                required
                className="input-control"
                style={{ paddingLeft: '36px' }}
                placeholder="e.g. 550e8400-e29b-41d4-a716-446655440000"
                value={patientId}
                onChange={(e) => setPatientId(e.target.value)}
              />
            </div>
            <button type="submit" disabled={loading} className="btn btn-primary">
              {loading ? 'Searching...' : 'Fetch History'}
            </button>
          </div>
        </form>
      </div>

      {error && (
        <div style={{ padding: '12px 16px', borderRadius: '8px', backgroundColor: 'var(--risk-urgent-bg)', color: 'var(--risk-urgent)', marginBottom: '20px', maxWidth: '640px', display: 'flex', alignItems: 'center', gap: '8px' }}>
          <AlertCircle size={18} />
          <span>{error}</span>
        </div>
      )}

      {/* Results */}
      {historyData && (
        <div style={{ maxWidth: '720px' }}>
          <div style={{ fontSize: '15px', fontWeight: '700', marginBottom: '12px' }}>
            Patient Record: {historyData.patient_id} ({historyData.count || 0} cases found)
          </div>

          {historyData.reason && (
            <div className="text-muted" style={{ padding: '12px', background: 'var(--surface-alt)', borderRadius: '6px', fontSize: '13px', marginBottom: '16px' }}>
              Backend note: {historyData.reason}
            </div>
          )}

          {(!historyData.history || historyData.history.length === 0) ? (
            <div className="card text-muted" style={{ textAlign: 'center', padding: '40px' }}>
              No lesion case history found for patient ID `{historyData.patient_id}`.
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
              {historyData.history.map((item, idx) => (
                <div key={idx} className="card" style={{ padding: '16px' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '8px' }}>
                    <span style={{ fontWeight: '700', fontFamily: 'JetBrains Mono' }}>Case #{item.id || idx + 1}</span>
                    <span className="text-muted" style={{ fontSize: '12px' }}>{item.created_at}</span>
                  </div>
                  <pre style={{ fontSize: '12px', background: 'var(--surface-alt)', padding: '10px', borderRadius: '4px', overflowX: 'auto' }}>
                    {JSON.stringify(item, null, 2)}
                  </pre>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
