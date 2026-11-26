import React, { useState } from 'react';
import { Search, Plus, UserCheck, ShieldAlert, Trash2, Edit, Key } from 'lucide-react';
import ConfirmModal from '../components/ConfirmModal';

export default function Users({ users, onSelectUser }) {
  const [searchTerm, setSearchTerm] = useState('');
  const [roleFilter, setRoleFilter] = useState('ALL');
  const [userList, setUserList] = useState(users);
  
  // Destructive delete modal state
  const [deleteTarget, setDeleteTarget] = useState(null);

  const filteredUsers = userList.filter(u => {
    const matchesSearch = u.email.toLowerCase().includes(searchTerm.toLowerCase()) || 
                          u.full_name.toLowerCase().includes(searchTerm.toLowerCase());
    const matchesRole = roleFilter === 'ALL' || u.role.toLowerCase() === roleFilter.toLowerCase();
    return matchesSearch && matchesRole;
  });

  const handleDeleteConfirm = () => {
    if (deleteTarget) {
      setUserList(userList.filter(u => u.id !== deleteTarget.id));
      setDeleteTarget(null);
    }
  };

  return (
    <div>
      {/* Title & Actions */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '24px' }}>
        <div>
          <h1 className="page-title">User Account Management</h1>
          <p className="text-muted" style={{ fontSize: '13px', marginTop: '2px' }}>
            Manage identity, system roles, email verifications, and clinical access permissions.
          </p>
        </div>
        <button className="btn btn-primary">
          <Plus size={16} />
          Add User
        </button>
      </div>

      {/* Filter & Search Bar */}
      <div className="card" style={{ padding: '16px', marginBottom: '20px', display: 'flex', gap: '16px', alignItems: 'center' }}>
        <div style={{ flex: 1, position: 'relative' }}>
          <Search size={16} style={{ position: 'absolute', left: '12px', top: '10px', color: 'var(--text-muted)' }} />
          <input
            type="text"
            className="input-control"
            style={{ paddingLeft: '36px' }}
            placeholder="Search users by name or email address..."
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
          />
        </div>

        <div style={{ display: 'flex', gap: '8px' }}>
          {['ALL', 'doctor', 'patient', 'admin'].map((role) => (
            <button
              key={role}
              onClick={() => setRoleFilter(role)}
              className={`btn btn-sm ${roleFilter === role ? 'btn-primary' : 'btn-secondary'}`}
              style={{ textTransform: 'capitalize' }}
            >
              {role}
            </button>
          ))}
        </div>
      </div>

      {/* User Table */}
      <div className="table-container">
        <table className="data-table">
          <thead>
            <tr>
              <th>UID</th>
              <th>Email Address</th>
              <th>Full Name</th>
              <th>Role</th>
              <th>Email Status</th>
              <th>Created Date</th>
              <th style={{ textAlign: 'right' }}>Actions</th>
            </tr>
          </thead>
          <tbody>
            {filteredUsers.map((u) => (
              <tr key={u.id}>
                <td style={{ fontFamily: 'JetBrains Mono', fontSize: '12px' }}>{u.id}</td>
                <td style={{ fontWeight: '500' }}>{u.email}</td>
                <td>{u.full_name}</td>
                <td>
                  <span className={`badge badge-role-${u.role}`}>{u.role}</span>
                </td>
                <td>
                  {u.confirmed ? (
                    <span style={{ color: 'var(--risk-low)', fontSize: '12px', fontWeight: '500' }}>✅ Verified</span>
                  ) : (
                    <span style={{ color: 'var(--risk-high)', fontSize: '12px', fontWeight: '500' }}>⚠️ Unconfirmed</span>
                  )}
                </td>
                <td>{u.created_at}</td>
                <td style={{ textAlign: 'right' }}>
                  <div style={{ display: 'flex', gap: '4px', justifyContent: 'flex-end' }}>
                    <button onClick={() => onSelectUser(u)} className="btn-icon" title="View details & edit role">
                      <Edit size={16} />
                    </button>
                    <button onClick={() => setDeleteTarget(u)} className="btn-icon" title="Delete account">
                      <Trash2 size={16} color="var(--risk-urgent)" />
                    </button>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Confirmation Modal for Destructive Delete (per ui.md §4.5) */}
      <ConfirmModal
        isOpen={!!deleteTarget}
        title={`Delete user account ${deleteTarget?.email}?`}
        message="This action will permanently delete the auth record."
        consequence={`Deleting ${deleteTarget?.full_name} (${deleteTarget?.role}) cannot be undone. Their past reviewed cases will remain in system logs but display 'Deleted User'.`}
        onConfirm={handleDeleteConfirm}
        onCancel={() => setDeleteTarget(null)}
        confirmText="Confirm Delete User"
      />
    </div>
  );
}
