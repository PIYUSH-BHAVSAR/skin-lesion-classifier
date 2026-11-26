import React, { useState } from 'react';
import { Lock, Mail, Stethoscope, AlertCircle, CheckCircle } from 'lucide-react';
import { api } from '../services/api';

export default function AuthModal({ onLoginSuccess }) {
  const [email, setEmail] = useState('admin@system.com');
  const [password, setPassword] = useState('admin123');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');
    setLoading(true);

    try {
      const res = await api.login(email, password);
      onLoginSuccess(res.user);
    } catch (err) {
      setError(err.message || 'Login failed. Verify email/password and admin privileges.');
    } finally {
      setLoading(false);
    }
  };

  const handleQuickDemo = async () => {
    setEmail('admin@system.com');
    setPassword('admin123');
    setLoading(true);
    setError('');
    try {
      const res = await api.login('admin@system.com', 'admin123');
      onLoginSuccess(res.user);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="modal-backdrop">
      <div className="modal-content" style={{ width: '420px', padding: '32px' }}>
        <div style={{ textAlign: 'center', marginBottom: '24px' }}>
          <div style={{
            width: '56px',
            height: '56px',
            borderRadius: '12px',
            backgroundColor: 'var(--primary)',
            display: 'inline-flex',
            alignItems: 'center',
            justify: 'center',
            marginBottom: '12px'
          }}>
            <Stethoscope size={32} color="#FFFFFF" />
          </div>
          <h2 style={{ fontSize: '20px', fontWeight: '700', color: 'var(--text-primary)' }}>
            SkinAI Admin Login
          </h2>
          <p className="text-muted" style={{ fontSize: '13px', marginTop: '4px' }}>
            Clinical & Model Management Portal
          </p>
        </div>

        {error && (
          <div style={{
            padding: '10px 14px',
            borderRadius: '6px',
            backgroundColor: 'var(--risk-urgent-bg)',
            border: '1px solid rgba(220,38,38,0.2)',
            color: 'var(--risk-urgent)',
            fontSize: '13px',
            marginBottom: '16px',
            display: 'flex',
            alignItems: 'center',
            gap: '8px'
          }}>
            <AlertCircle size={16} />
            <span>{error}</span>
          </div>
        )}

        <form onSubmit={handleSubmit}>
          <div style={{ marginBottom: '16px' }}>
            <label className="label-caps" style={{ display: 'block', marginBottom: '6px' }}>
              Admin Email
            </label>
            <div style={{ position: 'relative' }}>
              <Mail size={16} style={{ position: 'absolute', left: '12px', top: '12px', color: 'var(--text-muted)' }} />
              <input
                type="email"
                required
                className="input-control"
                style={{ paddingLeft: '36px' }}
                placeholder="admin@system.com"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
              />
            </div>
          </div>

          <div style={{ marginBottom: '20px' }}>
            <label className="label-caps" style={{ display: 'block', marginBottom: '6px' }}>
              Password
            </label>
            <div style={{ position: 'relative' }}>
              <Lock size={16} style={{ position: 'absolute', left: '12px', top: '12px', color: 'var(--text-muted)' }} />
              <input
                type="password"
                required
                className="input-control"
                style={{ paddingLeft: '36px' }}
                placeholder="••••••••"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
              />
            </div>
          </div>

          <button
            type="submit"
            disabled={loading}
            className="btn btn-primary"
            style={{ width: '100%', padding: '12px', fontSize: '15px', fontWeight: '600', marginBottom: '12px' }}
          >
            {loading ? 'Authenticating Token...' : 'Sign In as Admin'}
          </button>
        </form>

        <div style={{ textAlign: 'center', borderTop: '1px solid var(--border)', paddingTop: '16px', marginTop: '12px' }}>
          <button
            onClick={handleQuickDemo}
            className="btn btn-secondary btn-sm"
            style={{ width: '100%' }}
          >
            <CheckCircle size={14} />
            Quick Demo Login (admin@system.com)
          </button>
        </div>
      </div>
    </div>
  );
}
