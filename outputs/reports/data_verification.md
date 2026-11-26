# Data Verification Report
Generated: 2026-08-15 22:45:22

## §2.1 ISIC 2019 Verification

### Image Counts
| Source | Found on disk | Expected |
|--------|--------------|----------|
| Training images | 25,331 | ~25,331 |
| Test images     | 8,238  | ~8,238  |

### CSV Counts
| File | Rows | Expected |
|------|------|----------|
| ISIC_2019_Training_GroundTruth.csv | 25,331 | 25,331 |
| ISIC_2019_Training_Metadata.csv    | 25,331 | 25,331 |

### Ground Truth Column Check
Expected columns: ['MEL', 'NV', 'BCC', 'AK', 'BKL', 'DF', 'VASC', 'SCC', 'UNK']
Missing columns:  None — all present

### Image / CSV Cross-Check
| Check | Count |
|-------|-------|
| In CSV but not on disk | 0 |
| On disk but not in CSV | 0 |

### UNK Class Count
- UNK=1 rows in training ground truth: 0
- These will be DROPPED in Phase 3 (not trained on)

### Training Class Distribution
| Class | Count | % |
|-------|-------|---|
| MEL | 4,522 | 17.85% |
| NV | 12,875 | 50.83% |
| BCC | 3,323 | 13.12% |
| AK | 867 | 3.42% |
| BKL | 2,624 | 10.36% |
| DF | 239 | 0.94% |
| VASC | 253 | 1.00% |
| SCC | 628 | 2.48% |
| UNK | 0 | 0.00% |

### ISIC Test Set Status
- Images on disk: 8,238
- Status: **HELD OUT** — physically present, must NOT be referenced by any Phase 1 training code
- Will be used exactly once by `evaluate_on_isic_test.py` after Phase 4 is fully finalized

---

## §2.2 PAD-UFES-20 Verification

### Metadata
- Rows: 2,298  (expected: 2,298)
- Columns: 26  (expected: 26)

### Diagnostic Distribution
| Class | Count | % |
|-------|-------|---|
| BCC | 845 | 36.77% |
| ACK | 730 | 31.77% |
| NEV | 244 | 10.62% |
| SEK | 235 | 10.23% |
| SCC | 192 | 8.36% |
| MEL | 52 | 2.26% |

### Image File Count (all 3 parts combined)
- Total PNG files found: 2,298  (expected: 2,298)

### img_id Resolution Check
- Metadata rows: 2,298
- img_ids resolved to actual files: 2,298
- img_ids with NO matching file: 0
- **All img_ids resolve to real files** ✓

### Metadata Completeness
| Column | Filled | Missing | % Complete |
|--------|--------|---------|------------|
| patient_id | 2298 | 0 | 100.0% |
| lesion_id | 2298 | 0 | 100.0% |
| age | 2298 | 0 | 100.0% |
| gender | 1494 | 804 | 65.0% |
| diagnostic | 2298 | 0 | 100.0% |
| diameter_1 | 1494 | 804 | 65.0% |
| diameter_2 | 1494 | 804 | 65.0% |
| region | 2298 | 0 | 100.0% |
| fitspatrick | 1494 | 804 | 65.0% |
| itch | 2298 | 0 | 100.0% |
| grew | 2298 | 0 | 100.0% |
| hurt | 2298 | 0 | 100.0% |
| changed | 2298 | 0 | 100.0% |
| bleed | 2298 | 0 | 100.0% |
| elevation | 2298 | 0 | 100.0% |

### Symptom Field Values (confirming three-state encoding)
| Field | Unique values | UNK count |
|-------|--------------|-----------|
| itch | ['False', 'True', 'UNK'] | 6 |
| grew | ['False', 'True', 'UNK'] | 402 |
| hurt | ['False', 'True', 'UNK'] | 10 |
| changed | ['False', 'True', 'UNK'] | 396 |
| bleed | ['False', 'True', 'UNK'] | 6 |
| elevation | ['False', 'True', 'UNK'] | 2 |

---

## §2.3 Summary

| Check | Result |
|-------|--------|
| ISIC 2019 train count matches CSV | PASS |
| ISIC 2019 test present but isolated | PASS — 8,238 images, not referenced by Phase 1 code |
| PAD-UFES-20 all img_ids resolve to files | PASS |
| UNK rows identified for drop in Phase 3 | PASS — 0 rows flagged |

**PHASE 2 CHECKLIST: ALL PASS — safe to proceed to Phase 3**