import React, { useState } from 'react';
import { Link2, Plus, Trash2, Search, Stethoscope, User } from 'lucide-react';
import ConfirmModal from '../components/ConfirmModal';

export default function DoctorPatientLinks({ links }) {
  const [linkList, setLinkList] = useState(links);
  const [filterDoctor, setFilterDoctor] = useState('ALL');
  const [deleteTarget, setDeleteTarget] = useState(null);
  const [showAddModal, setShowAddModal] = useState(false);

  const [newDoctorEmail, setNewDoctorEmail] = useState('');
  const [newPatientEmail, setNewPatientEmail] = useState('');

  const doctors = Array.from(new Set(linkList.map(l => l.doctor_name)));

  const filteredLinks = linkList.filter(l => {
    return filterDoctor === 'ALL' || l.doctor_name === filterDoctor;
  });

  const handleAddLink = (e) => {
    e.preventDefault();
    if (!newDoctorEmail || !newPatientEmail) return;

    const newLink = {
      id: `link-${Date.now()}`,
      doctor_name: "Dr. Assigned Doctor",
      doctor_email: newDoctorEmail,
      patient_name: "Patient " + newPatientEmail.split('@')[0],
      patient_email: newPatientEmail,
      linked_at: new Date().toISOString().replace('T', ' ').substring(0, 16)
    };

    setLinkList([newLink, ...linkList]);
    setShowAddModal(false);
    setNewDoctorEmail('');
    setNewPatientEmail('');
  };

  const handleRemoveConfirm = () => {
    if (deleteTarget) {
      setLinkList(linkList.filter(l => l.id !== deleteTarget.id));
      setDeleteTarget(null);
    }
  };

  return (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '24px' }}>
        <div>
          <h1 className="page-title">Doctor–Patient Relationships</h1>
          <p className="text-muted" style={{ fontSize: '13px', marginTop: '2px' }}>
            Manage clinical assignments and patient access control for physicians.
          </p>
        </div>
        <button onClick={() => setShowAddModal(true)} className="btn btn-primary">
          <Plus size={16} />
          Add Doctor Link
        </button>
      </div>

      {/* Filter by Doctor */}
      <div className="card" style={{ padding: '16px', marginBottom: '20px', display: 'flex', alignItems: 'center', gap: '16px' }}>
        <span className="label-caps">Filter by Doctor:</span>
        <select
          className="select-control"
          style={{ width: '260px' }}
          value={filterDoctor}
          onChange={(e) => setFilterDoctor(e.target.value)}
        >
          <option value="ALL">All Doctors</option>
          {doctors.map(d => (
            <option key={d} value={d}>{d}</option>
          ))}
        </select>
      </div>

      {/* Links Table */}
      <div className="table-container">
        <table className="data-table">
          <thead>
            <tr>
              <th>Assigned Doctor</th>
              <th>Doctor Email</th>
              <th>Patient Name</th>
              <th>Patient Email</th>
              <th>Linked Date</th>
              <th style={{ textAlign: 'right' }}>Actions</th>
            </tr>
          </thead>
          <tbody>
            {filteredLinks.map((l) => (
              <tr key={l.id}>
                <td style={{ fontWeight: '600', color: 'var(--primary-dark)' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                    <Stethoscope size={16} color="var(--primary)" />
                    {l.doctor_name}
                  </div>
                </td>
                <td>{l.doctor_email}</td>
                <td style={{ fontWeight: '500' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                    <User size={16} color="var(--text-muted)" />
                    {l.patient_name}
                  </div>
                </td>
                <td>{l.patient_email}</td>
                <td>{l.linked_at}</td>
                <td style={{ textAlign: 'right' }}>
                  <button onClick={() => setDeleteTarget(l)} className="btn-icon" title="Unlink relationship">
                    <Trash2 size={16} color="var(--risk-urgent)" />
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Add Link Modal */}
      {showAddModal && (
        <div className="modal-backdrop">
          <div className="modal-content">
            <h3 style={{ fontSize: '18px', fontWeight: '700', marginBottom: '16px' }}>
              Create Doctor–Patient Relationship
            </h3>
            <form onSubmit={handleAddLink}>
              <div style={{ marginBottom: '16px' }}>
                <label className="label-caps" style={{ display: 'block', marginBottom: '6px' }}>Doctor Email</label>
                <input
                  type="email"
                  required
                  className="input-control"
                  placeholder="dr_smith@clinic.com"
                  value={newDoctorEmail}
                  onChange={(e) => setNewDoctorEmail(e.target.value)}
                />
              </div>
              <div style={{ marginBottom: '20px' }}>
                <label className="label-caps" style={{ display: 'block', marginBottom: '6px' }}>Patient Email</label>
                <input
                  type="email"
                  required
                  className="input-control"
                  placeholder="patient@example.com"
                  value={newPatientEmail}
                  onChange={(e) => setNewPatientEmail(e.target.value)}
                />
              </div>
              <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '10px' }}>
                <button type="button" onClick={() => setShowAddModal(false)} className="btn btn-secondary">
                  Cancel
                </button>
                <button type="submit" className="btn btn-primary">
                  Create Link
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Confirm Unlink Modal */}
      <ConfirmModal
        isOpen={!!deleteTarget}
        title={`Unlink ${deleteTarget?.doctor_name} from ${deleteTarget?.patient_name}?`}
        message="This will remove physician access permissions for this patient."
        consequence="The doctor will no longer be able to review new cases submitted by this patient."
        onConfirm={handleRemoveConfirm}
        onCancel={() => setDeleteTarget(null)}
        confirmText="Remove Link"
      />
    </div>
  );
}
