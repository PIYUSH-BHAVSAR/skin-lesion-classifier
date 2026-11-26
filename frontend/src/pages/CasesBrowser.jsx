import React, { useState } from 'react';
import { Search, Download, Eye, Filter, Calendar } from 'lucide-react';

export default function CasesBrowser({ cases, onSelectCase }) {
  const [searchTerm, setSearchTerm] = useState('');
  const [statusFilter, setStatusFilter] = useState('ALL');
  const [riskFilter, setRiskFilter] = useState('ALL');

  const filteredCases = cases.filter(c => {
    const matchesSearch = c.case_id.toLowerCase().includes(searchTerm.toLowerCase()) ||
                          c.patient_name.toLowerCase().includes(searchTerm.toLowerCase());
    const matchesStatus = statusFilter === 'ALL' || c.status === statusFilter;
    const matchesRisk = riskFilter === 'ALL' || c.risk_category === riskFilter;
    return matchesSearch && matchesStatus && matchesRisk;
  });

  const handleExportCSV = () => {
    const headers = ['case_id', 'patient_name', 'patient_email', 'anatom_site', 'submitted_at', 'status', 'risk_category'];
    const rows = filteredCases.map(c => [
      c.case_id, c.patient_name, c.patient_email, c.anatom_site, c.submitted_at, c.status, c.risk_category
    ]);
    const csvContent = "data:text/csv;charset=utf-8," + [headers.join(','), ...rows.map(r => r.join(','))].join('\n');
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement("a");
    link.setAttribute("href", encodedUri);
    link.setAttribute("download", `lesion_cases_export_${new Date().toISOString().substring(0,10)}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div>
      {/* Title & CSV Export */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '24px' }}>
        <div>
          <h1 className="page-title">Lesion Cases Browser</h1>
          <p className="text-muted" style={{ fontSize: '13px', marginTop: '2px' }}>
            Comprehensive database of all submitted lesion cases, AI predictions, and doctor verdicts.
          </p>
        </div>
        <button onClick={handleExportCSV} className="btn btn-secondary">
          <Download size={16} />
          Export CSV Data
        </button>
      </div>

      {/* Search & Filters */}
      <div className="card" style={{ padding: '16px', marginBottom: '20px', display: 'flex', gap: '16px', flexWrap: 'wrap', alignItems: 'center' }}>
        <div style={{ flex: 1, minWidth: '240px', position: 'relative' }}>
          <Search size={16} style={{ position: 'absolute', left: '12px', top: '10px', color: 'var(--text-muted)' }} />
          <input
            type="text"
            className="input-control"
            style={{ paddingLeft: '36px' }}
            placeholder="Search by Case ID or Patient Name..."
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
          />
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span className="label-caps">Status:</span>
          <select
            className="select-control"
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
          >
            <option value="ALL">All Statuses</option>
            <option value="pending">Pending</option>
            <option value="processed">Processed</option>
            <option value="reviewed">Reviewed</option>
          </select>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span className="label-caps">Risk Level:</span>
          <select
            className="select-control"
            value={riskFilter}
            onChange={(e) => setRiskFilter(e.target.value)}
          >
            <option value="ALL">All Risks</option>
            <option value="Urgent Referral">Urgent Referral</option>
            <option value="High Risk">High Risk</option>
            <option value="Low Risk">Low Risk</option>
            <option value="Uncertain">Uncertain</option>
          </select>
        </div>
      </div>

      {/* Cases Table with Risk column FIRST (per ui.md §5.3) */}
      <div className="table-container">
        <table className="data-table">
          <thead>
            <tr>
              <th>Case ID</th>
              <th>Risk Category (Scan Priority)</th>
              <th>Patient Name</th>
              <th>Anatomical Site</th>
              <th>Submitted At</th>
              <th>Workflow Status</th>
              <th style={{ textAlign: 'right' }}>Inspect</th>
            </tr>
          </thead>
          <tbody>
            {filteredCases.map((c) => (
              <tr key={c.case_id} onClick={() => onSelectCase(c)}>
                <td style={{ fontFamily: 'JetBrains Mono', fontWeight: '600' }}>{c.case_id}</td>
                <td>
                  <span className={`badge ${
                    c.risk_category?.includes('Urgent') ? 'badge-risk-urgent' :
                    c.risk_category?.includes('High') ? 'badge-risk-high' :
                    c.risk_category?.includes('Low') ? 'badge-risk-low' : 'badge-risk-uncertain'
                  }`}>
                    {c.risk_category || 'Uncertain'}
                  </span>
                </td>
                <td style={{ fontWeight: '500' }}>{c.patient_name}</td>
                <td>{c.anatom_site}</td>
                <td>{c.submitted_at}</td>
                <td>
                  <span className={`badge badge-status-${c.status}`}>{c.status}</span>
                </td>
                <td style={{ textAlign: 'right' }}>
                  <button className="btn btn-secondary btn-sm">
                    <Eye size={14} />
                    View Case
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
