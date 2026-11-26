import React, { useState, useEffect } from 'react';
import Sidebar from './components/Sidebar';
import TopBar from './components/TopBar';
import AuthModal from './components/AuthModal';

import ModelPlayground from './pages/ModelPlayground';
import DoctorReviews from './pages/DoctorReviews';
import PatientHistory from './pages/PatientHistory';
import SystemStatus from './pages/SystemStatus';

import { api } from './services/api';

export default function App() {
  const [user, setUser] = useState(api.getUser());
  const [activeTab, setActiveTab] = useState('playground');
  const [health, setHealth] = useState(null);

  const fetchHealth = async () => {
    try {
      const h = await api.getHealth();
      setHealth(h);
    } catch (e) {
      setHealth({ status: 'offline', device: 'unknown', supabase: 'unreachable' });
    }
  };

  useEffect(() => {
    fetchHealth();
  }, []);

  const handleLogout = () => {
    api.logout();
    setUser(null);
  };

  if (!user) {
    return <AuthModal onLoginSuccess={(u) => { setUser(u); fetchHealth(); }} />;
  }

  return (
    <div className="app-container">
      {/* Sidebar Navigation */}
      <Sidebar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
      />

      {/* Main Content Area */}
      <div className="main-content">
        <TopBar
          activeTab={activeTab}
          user={user}
          onLogout={handleLogout}
          health={health}
        />

        <main className="content-body">
          {activeTab === 'playground' && <ModelPlayground />}
          {activeTab === 'review' && <DoctorReviews />}
          {activeTab === 'history' && <PatientHistory />}
          {activeTab === 'health' && <SystemStatus health={health} onRefreshHealth={fetchHealth} />}
        </main>
      </div>
    </div>
  );
}
