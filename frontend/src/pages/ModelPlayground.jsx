import React, { useState } from 'react';
import { Upload, Play, RefreshCw, AlertOctagon, CheckCircle2, Image as ImageIcon, Sliders, AlertCircle } from 'lucide-react';
import { api } from '../services/api';

export default function ModelPlayground() {
  const [imageFile, setImageFile] = useState(null);
  const [imagePreview, setImagePreview] = useState(null);

  // Clinical parameters
  const [age, setAge] = useState(45);
  const [sex, setSex] = useState('MALE');
  const [anatomSite, setAnatomSite] = useState('back');
  const [fitzpatrick, setFitzpatrick] = useState(2);
  const [symptoms, setSymptoms] = useState({
    itch: false, grew: false, changed: false, hurt: false, bleed: false, elevated: false
  });

  // Red flags
  const [redFlags, setRedFlags] = useState({
    growing_rapidly: false, painful: false, immune_compromised: false, firm_texture: false, fixed_to_skin: false
  });

  // Pipeline state & results
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);

  const currentMode = (age || sex || anatomSite) ? 'fused' : 'image_only';

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setImageFile(file);
      setImagePreview(URL.createObjectURL(file));
      setError('');
    }
  };

  const handleRunPrediction = async () => {
    if (!imageFile) {
      setError('Please select or drag an image file to analyze.');
      return;
    }

    setError('');
    setLoading(true);
    setResult(null);

    try {
      const res = await api.predict(imageFile, { age, sex, anatom_site: anatomSite, fitzpatrick, ...symptoms }, redFlags);
      setResult(res);
    } catch (err) {
      setError(err.message || 'Error running model prediction on backend.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      {/* Title */}
      <div style={{ marginBottom: '24px' }}>
        <h1 className="page-title">🤖 Model Test Playground</h1>
        <p className="text-muted" style={{ fontSize: '13px', marginTop: '2px' }}>
          Upload a lesion image to execute the live PyTorch model pipeline on FastAPI (`http://localhost:8000/predict`).
        </p>
      </div>

      {error && (
        <div style={{
          padding: '12px 16px',
          borderRadius: '8px',
          backgroundColor: 'var(--risk-urgent-bg)',
          border: '1px solid rgba(220,38,38,0.2)',
          color: 'var(--risk-urgent)',
          fontSize: '13px',
          marginBottom: '20px',
          display: 'flex',
          alignItems: 'center',
          gap: '8px'
        }}>
          <AlertCircle size={18} />
          <span>{error}</span>
        </div>
      )}

      {/* Input Section */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '20px', marginBottom: '20px' }}>
        {/* Upload Zone */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">1. Lesion Image File</h3>
            <span className="badge badge-status-processed">Mode: {currentMode}</span>
          </div>

          <div style={{
            border: '2px dashed var(--border)',
            borderRadius: '8px',
            padding: '24px',
            textAlign: 'center',
            backgroundColor: 'var(--surface-alt)',
            marginBottom: '16px'
          }}>
            {imagePreview ? (
              <img
                src={imagePreview}
                alt="Selected lesion"
                style={{ maxHeight: '200px', borderRadius: '6px', margin: '0 auto 12px auto', display: 'block', border: '1px solid var(--border)' }}
              />
            ) : (
              <ImageIcon size={48} color="var(--text-muted)" style={{ margin: '0 auto 12px auto', display: 'block' }} />
            )}
            
            <label className="btn btn-primary" style={{ cursor: 'pointer' }}>
              <Upload size={16} />
              {imageFile ? 'Change Image File' : 'Select Lesion Image'}
              <input type="file" accept="image/*" onChange={handleFileChange} style={{ display: 'none' }} />
            </label>
            {imageFile && (
              <div style={{ fontSize: '12px', color: 'var(--text-muted)', marginTop: '8px', fontFamily: 'JetBrains Mono' }}>
                {imageFile.name} ({(imageFile.size / 1024).toFixed(1)} KB)
              </div>
            )}
          </div>
        </div>

        {/* Clinical Parameters Form */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">2. Clinical Metadata (Optional)</h3>
            <span className="text-muted" style={{ fontSize: '12px' }}>Multimodal Fusion</span>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '12px', marginBottom: '12px' }}>
            <div>
              <label className="label-caps" style={{ display: 'block', marginBottom: '4px' }}>Age</label>
              <input
                type="number"
                className="input-control"
                value={age}
                onChange={(e) => setAge(Number(e.target.value))}
              />
            </div>
            <div>
              <label className="label-caps" style={{ display: 'block', marginBottom: '4px' }}>Sex</label>
              <select className="select-control" value={sex} onChange={(e) => setSex(e.target.value)}>
                <option value="MALE">MALE</option>
                <option value="FEMALE">FEMALE</option>
              </select>
            </div>
            <div>
              <label className="label-caps" style={{ display: 'block', marginBottom: '4px' }}>Anatomical Site</label>
              <select className="select-control" value={anatomSite} onChange={(e) => setAnatomSite(e.target.value)}>
                <option value="back">Back</option>
                <option value="scalp">Scalp</option>
                <option value="face">Face</option>
                <option value="chest">Chest</option>
                <option value="arm">Arm</option>
                <option value="leg">Leg</option>
              </select>
            </div>
            <div>
              <label className="label-caps" style={{ display: 'block', marginBottom: '4px' }}>Fitzpatrick Scale</label>
              <select className="select-control" value={fitzpatrick} onChange={(e) => setFitzpatrick(Number(e.target.value))}>
                {[1, 2, 3, 4, 5, 6].map(n => (
                  <option key={n} value={n}>Type {n}</option>
                ))}
              </select>
            </div>
          </div>

          <div className="label-caps" style={{ marginBottom: '6px' }}>Symptoms</div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '8px', fontSize: '12px' }}>
            {Object.keys(symptoms).map(key => (
              <label key={key} style={{ display: 'flex', alignItems: 'center', gap: '6px', cursor: 'pointer' }}>
                <input
                  type="checkbox"
                  checked={symptoms[key]}
                  onChange={(e) => setSymptoms({ ...symptoms, [key]: e.target.checked })}
                />
                <span style={{ textTransform: 'capitalize' }}>{key}</span>
              </label>
            ))}
          </div>
        </div>
      </div>

      {/* Action Button */}
      <div style={{ marginBottom: '24px' }}>
        <button
          onClick={handleRunPrediction}
          disabled={loading || !imageFile}
          className="btn btn-primary"
          style={{ width: '100%', padding: '14px', fontSize: '16px', fontWeight: '700' }}
        >
          {loading ? (
            <>
              <RefreshCw size={18} className="spin" style={{ animation: 'spin 1s linear infinite' }} />
              Calling PyTorch Model on http://localhost:8000/predict...
            </>
          ) : (
            <>
              <Play size={18} />
              Execute Model Inference & Grad-CAM Analysis
            </>
          )}
        </button>
      </div>

      {/* RESULTS PANEL */}
      {result && (
        <div style={{ borderTop: '2px solid var(--primary)', paddingTop: '24px' }}>
          <h2 style={{ fontSize: '18px', fontWeight: '700', marginBottom: '16px' }}>
            Live Inference Output
          </h2>

          {/* Equal Size Side-by-Side Images */}
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '20px', marginBottom: '20px' }}>
            <div className="card" style={{ padding: '16px', textAlign: 'center' }}>
              <div className="label-caps" style={{ marginBottom: '10px' }}>Original Upload</div>
              <img
                src={imagePreview}
                alt="Uploaded lesion"
                style={{ width: '100%', height: '260px', objectFit: 'cover', borderRadius: '6px', border: '1px solid var(--border)' }}
              />
            </div>

            <div className="card" style={{ padding: '16px', textAlign: 'center' }}>
              <div className="label-caps" style={{ marginBottom: '10px', color: 'var(--primary)' }}>Real Grad-CAM Heatmap</div>
              {result.gradcam_image ? (
                <img
                  src={result.gradcam_image.startsWith('data:') ? result.gradcam_image : `data:image/png;base64,${result.gradcam_image}`}
                  alt="GradCAM"
                  style={{ width: '100%', height: '260px', objectFit: 'cover', borderRadius: '6px', border: '1px solid var(--border)' }}
                />
              ) : (
                <div style={{ height: '260px', display: 'flex', alignItems: 'center', justifyContent: 'center', background: 'var(--surface-alt)', color: 'var(--text-muted)' }}>
                  Grad-CAM image not generated
                </div>
              )}
            </div>
          </div>

          {/* Risk Banner */}
          <div className={`risk-banner ${
            result.risk_category?.includes('Urgent') ? 'urgent' :
            result.risk_category?.includes('High') ? 'high' : 'low'
          }`}>
            <div>
              <div style={{ fontSize: '12px', textTransform: 'uppercase', opacity: 0.9 }}>
                Predicted Class: {result.top_class} ({result.cancer_or_not})
              </div>
              <div style={{ fontSize: '22px', fontWeight: '800' }}>
                {result.risk_category}
              </div>
              {result.red_flag_triggered && (
                <div style={{ fontSize: '13px', marginTop: '4px', opacity: 0.95 }}>
                  ✅ Safety Rule: {result.red_flag_reason || 'Red Flag activated'}
                </div>
              )}
            </div>
            <div style={{ textAlign: 'right' }}>
              <div style={{ fontSize: '13px', opacity: 0.9 }}>Model Confidence</div>
              <div style={{ fontSize: '28px', fontWeight: '800' }}>
                {(result.confidence * 100).toFixed(1)}%
              </div>
            </div>
          </div>

          {/* Probabilities & ABCD Scores */}
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '20px' }}>
            {/* Probabilities */}
            <div className="card">
              <h3 className="card-title" style={{ marginBottom: '14px' }}>Full Class Probabilities</h3>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                {Object.entries(result.full_class_probabilities || {}).map(([cls, prob]) => (
                  <div key={cls}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px', fontWeight: '600', marginBottom: '2px' }}>
                      <span>{cls}</span>
                      <span>{(prob * 100).toFixed(1)}%</span>
                    </div>
                    <div className="progress-bar-bg">
                      <div
                        className="progress-bar-fill"
                        style={{
                          width: `${(prob * 100).toFixed(1)}%`,
                          backgroundColor: cls === result.top_class ? 'var(--primary)' : '#94A3B8'
                        }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* ABCD Scores */}
            {result.abcd_scores && (
              <div className="card">
                <h3 className="card-title" style={{ marginBottom: '14px' }}>ABCD Dermoscopy Score Calculator</h3>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: '12px', marginBottom: '16px' }}>
                  <div style={{ background: 'var(--surface-alt)', padding: '12px', borderRadius: '6px' }}>
                    <div className="label-caps">Asymmetry (A)</div>
                    <div style={{ fontSize: '20px', fontWeight: '700' }}>{result.abcd_scores.asymmetry}</div>
                  </div>
                  <div style={{ background: 'var(--surface-alt)', padding: '12px', borderRadius: '6px' }}>
                    <div className="label-caps">Border (B)</div>
                    <div style={{ fontSize: '20px', fontWeight: '700' }}>{result.abcd_scores.border}</div>
                  </div>
                  <div style={{ background: 'var(--surface-alt)', padding: '12px', borderRadius: '6px' }}>
                    <div className="label-caps">Color (C)</div>
                    <div style={{ fontSize: '20px', fontWeight: '700' }}>{result.abcd_scores.color}</div>
                  </div>
                  <div style={{ background: 'var(--surface-alt)', padding: '12px', borderRadius: '6px' }}>
                    <div className="label-caps">Diameter (D)</div>
                    <div style={{ fontSize: '20px', fontWeight: '700' }}>{result.abcd_scores.diameter}</div>
                  </div>
                </div>

                <div style={{ padding: '12px', backgroundColor: 'var(--primary-dark)', color: '#FFFFFF', borderRadius: '6px', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <div>
                    <div style={{ fontSize: '11px', textTransform: 'uppercase', color: 'var(--accent)' }}>Total Dermoscopy Score</div>
                    <div style={{ fontSize: '20px', fontWeight: '800' }}>TDS: {result.abcd_scores.tds}</div>
                  </div>
                  <div style={{ fontSize: '13px', fontWeight: '700', padding: '4px 10px', borderRadius: '4px', backgroundColor: 'rgba(255,255,255,0.15)' }}>
                    {result.abcd_scores.status}
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
