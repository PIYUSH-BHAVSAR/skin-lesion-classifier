"""
Phase 8 — Safety Layer: Rule-Based Red-Flag System
Implementation Plan §8

Covers 6 rare cancer types with zero public image training data:
  1. Merkel Cell Carcinoma (MCC)
  2. Dermatofibrosarcoma Protuberans (DFSP)
  3. Kaposi Sarcoma (KS)
  4. Cutaneous T-Cell Lymphoma (CTCL / Mycosis Fungoides)
  5. Sebaceous Carcinoma
  6. Angiosarcoma

Each rule is sourced from published clinical criteria — no fabricated patterns.
Sources cited inline per rule. Rules are conservative (high sensitivity, accept
false positives) because the cost of a missed rare malignancy > cost of over-referral.

This module runs INDEPENDENTLY of the CNN — on questionnaire answers only.
If triggered: override the CNN output, force risk_category = "Urgent Referral".

Also implements the low-confidence fallback: if CNN top-class probability < threshold,
return "Uncertain — refer to dermatologist" regardless of predicted class.

Usage:
    from src.safety.red_flags import check_red_flags, check_low_confidence, RiskCategory

    result = check_red_flags(patient_data)
    if result["force_urgent_referral"]:
        # override CNN output
        ...

    conf_result = check_low_confidence(top_prob, predicted_class, threshold=CONFIDENCE_THRESHOLD)
"""

from dataclasses import dataclass, field
from typing import Optional

# ---------------------------------------------------------------------------
# Risk categories (used by API response schema)
# ---------------------------------------------------------------------------
class RiskCategory:
    URGENT_REFERRAL  = "Urgent Referral"
    HIGH_RISK        = "High Risk — Dermatologist Review"
    MODERATE_RISK    = "Moderate Risk — Monitor Closely"
    LOW_RISK         = "Low Risk — Routine Follow-up"
    UNCERTAIN        = "Uncertain — Refer to Dermatologist"


# ---------------------------------------------------------------------------
# Default confidence threshold
# Tuned on PAD-UFES-20 validation set in Phase 10.5 (temperature scaling).
# Start at 0.55 per plan §8; re-tuned after calibration in Phase 10.5.
# ---------------------------------------------------------------------------
CONFIDENCE_THRESHOLD: float = 0.55


# ---------------------------------------------------------------------------
# Patient data schema (what the API sends to this module)
# ---------------------------------------------------------------------------
@dataclass
class PatientData:
    """
    Questionnaire + demographic fields used by the red-flag rules.
    All fields optional — rules degrade gracefully when fields are missing.
    """
    age:               Optional[float] = None
    sex:               Optional[str]   = None   # 'male' | 'female' | None
    lesion_color:      Optional[str]   = None   # free text or list
    body_site:         Optional[str]   = None   # anatomical location
    grew:              Optional[bool]  = None   # lesion has grown
    grew_rapidly:      Optional[bool]  = None   # grew within weeks/months
    bleed:             Optional[bool]  = None
    itch:              Optional[bool]  = None
    hurt:              Optional[bool]  = None   # painful
    changed:           Optional[bool]  = None
    elevation:         Optional[bool]  = None   # raised/nodular
    immunocompromised: Optional[bool]  = None   # HIV+, transplant, chemo
    hiv_positive:      Optional[bool]  = None
    fitzpatrick:       Optional[int]   = None   # 1-6
    family_history:    Optional[bool]  = None
    # Raw dict passthrough for fields not in the dataclass
    extra:             dict            = field(default_factory=dict)

    def get(self, key: str, default=None):
        """Dict-like access for compatibility with plain dict inputs."""
        if hasattr(self, key):
            val = getattr(self, key)
            return val if val is not None else default
        return self.extra.get(key, default)

    @classmethod
    def from_dict(cls, d: dict) -> "PatientData":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        extra = {k: v for k, v in d.items() if k not in cls.__dataclass_fields__}
        return cls(**known, extra=extra)


# ---------------------------------------------------------------------------
# Individual red-flag rules — one function per rare cancer type
# ---------------------------------------------------------------------------

def _rule_merkel_cell(p: PatientData) -> Optional[dict]:
    """
    Merkel Cell Carcinoma (MCC) — AEIOU criteria.

    Source: Bichakjian CK et al. "Merkel Cell Carcinoma, Version 1.2018,
    NCCN Clinical Practice Guidelines in Oncology." J Natl Compr Canc Netw.
    2018;16(6):742-774. PMID 29891538.

    AEIOU criteria (≥3 = high suspicion):
      A = Asymptomatic (not painful/itchy)
      E = Expanding rapidly (growing within weeks)
      I = Immunosuppression
      O = Older than 50
      U = UV-exposed pale skin (Fitzpatrick I-III, or sun-exposed site)

    Additional: red/pink/violet/flesh-colored nodule on head/neck/extremities.
    Rule fires if ≥3 AEIOU criteria met.
    """
    score = 0
    criteria_met = []

    # A — Asymptomatic
    if p.hurt is False and p.itch is False:
        score += 1
        criteria_met.append("A: Asymptomatic (no pain, no itch)")

    # E — Expanding rapidly
    if p.grew_rapidly is True or p.grew is True:
        score += 1
        criteria_met.append("E: Expanding (lesion growing)")

    # I — Immunosuppression
    if p.immunocompromised is True or p.hiv_positive is True:
        score += 1
        criteria_met.append("I: Immunosuppressed")

    # O — Older than 50
    if p.age is not None and p.age > 50:
        score += 1
        criteria_met.append(f"O: Age > 50 (age={p.age:.0f})")

    # U — UV-exposed pale skin (Fitzpatrick I-III or head/neck/extremity site)
    uv_site = p.body_site and any(
        s in str(p.body_site).upper()
        for s in ['FACE', 'HEAD', 'NECK', 'SCALP', 'FOREARM', 'HAND', 'EAR']
    )
    pale_skin = p.fitzpatrick is not None and p.fitzpatrick <= 3
    if uv_site or pale_skin:
        score += 1
        criteria_met.append(
            f"U: UV-exposed site or pale skin "
            f"(site={p.body_site}, fitzpatrick={p.fitzpatrick})"
        )

    if score >= 3:
        return {
            "cancer_type":   "Merkel Cell Carcinoma (MCC)",
            "criteria":      criteria_met,
            "aeiou_score":   score,
            "source":        "NCCN Guidelines MCC v1.2018 — AEIOU criteria (Bichakjian et al.)",
            "message": (
                f"AEIOU score {score}/5 — ≥3 criteria met. "
                "Rapidly growing, asymptomatic nodule in older/immunosuppressed patient "
                "on UV-exposed site. MCC is aggressive — urgent referral required."
            )
        }
    return None


def _rule_dfsp(p: PatientData) -> Optional[dict]:
    """
    Dermatofibrosarcoma Protuberans (DFSP)

    Source: Llombart B et al. "Dermatofibrosarcoma protuberans: a comprehensive
    review and update on diagnosis and management." Semin Diagn Pathol.
    2013;30(1):13-28. PMID 23327728.

    Clinical pattern:
    - Young to middle-aged adult (20-50, but can occur at any age)
    - Slow-growing, indurated (firm/raised) plaque — may look scar-like initially
    - Trunk or proximal extremities (most common sites)
    - Often painless, skin-colored to reddish-brown
    - Key: history of very slow growth over years, now accelerating
    - NOT ulcerated or bleeding early (unlike SCC)

    Rule fires if: slow-then-rapid growth + trunk/proximal site + age 15-60
    + painless + raised/indurated.
    """
    trunk_site = p.body_site and any(
        s in str(p.body_site).upper()
        for s in ['TRUNK', 'CHEST', 'BACK', 'ABDOMEN', 'SHOULDER', 'THIGH', 'ARM']
    )
    young_adult = p.age is not None and 15 <= p.age <= 60
    slow_then_fast = (p.grew is True) and (p.hurt is False or p.hurt is None)
    raised = p.elevation is True

    criteria_met = []
    if slow_then_fast:  criteria_met.append("Slow-growing lesion now expanding (DFSP pattern)")
    if trunk_site:      criteria_met.append(f"Trunk/proximal extremity site ({p.body_site})")
    if young_adult:     criteria_met.append(f"Age 15-60 (age={p.age:.0f})")
    if raised:          criteria_met.append("Raised/indurated lesion")

    if len(criteria_met) >= 3:
        return {
            "cancer_type": "Dermatofibrosarcoma Protuberans (DFSP)",
            "criteria":    criteria_met,
            "source":      "Llombart et al. Semin Diagn Pathol 2013 — DFSP clinical pattern",
            "message": (
                "Slow-growing indurated plaque on trunk/proximal extremity in young adult. "
                "DFSP can mimic benign fibrous lesions — biopsy required."
            )
        }
    return None


def _rule_kaposi_sarcoma(p: PatientData) -> Optional[dict]:
    """
    Kaposi Sarcoma (KS)

    Source: Cesarman E et al. "Kaposi sarcoma." Nat Rev Dis Primers.
    2019;5(1):9. PMID 30705286.

    Clinical pattern (epidemic/HIV-associated KS — most common form):
    - Immunosuppressed (HIV+, transplant recipient)
    - Multiple pink/red/purple/brown macules, papules, or nodules
    - Lower extremities, face, oral mucosa
    - May be asymptomatic initially, can ulcerate
    - Often multiple simultaneous lesions

    Classic KS (elderly Mediterranean/Eastern European men):
    - Age > 60, male, lower extremity lesions, purple/brown

    Rule fires if: immunosuppressed + purple/red/brown lesion color
    OR (age > 60 + male + lower extremity + purple/brown).
    """
    purple_red = p.lesion_color and any(
        c in str(p.lesion_color).lower()
        for c in ['purple', 'violet', 'red', 'brown', 'pink']
    )
    lower_extremity = p.body_site and any(
        s in str(p.body_site).upper()
        for s in ['LEG', 'FOOT', 'ANKLE', 'THIGH', 'LOWER']
    )
    immunosuppressed = p.immunocompromised is True or p.hiv_positive is True
    elderly_male = (
        p.age is not None and p.age > 60
        and p.sex is not None and 'male' in str(p.sex).lower()
    )

    # Epidemic KS
    if immunosuppressed and purple_red:
        return {
            "cancer_type": "Kaposi Sarcoma (KS) — epidemic/HIV-associated pattern",
            "criteria":    [
                "Immunosuppressed patient",
                f"Lesion color consistent with KS ({p.lesion_color})"
            ],
            "source": "Cesarman et al. Nat Rev Dis Primers 2019",
            "message": (
                "Purple/red/brown lesion in immunosuppressed patient. "
                "Epidemic KS is strongly associated with HIV/immunosuppression — urgent referral."
            )
        }

    # Classic KS
    if elderly_male and purple_red and lower_extremity:
        return {
            "cancer_type": "Kaposi Sarcoma (KS) — classic pattern",
            "criteria":    [
                f"Elderly male (age={p.age:.0f})",
                f"Purple/brown lesion ({p.lesion_color})",
                f"Lower extremity site ({p.body_site})"
            ],
            "source": "Cesarman et al. Nat Rev Dis Primers 2019",
            "message": (
                "Purple/brown nodule on lower extremity in elderly male — classic KS pattern."
            )
        }
    return None


def _rule_ctcl(p: PatientData) -> Optional[dict]:
    """
    Cutaneous T-Cell Lymphoma (CTCL) — Mycosis Fungoides presentation.

    Source: Willemze R et al. "The 2018 update of the WHO-EORTC classification
    for primary cutaneous lymphomas." Blood. 2019;133(16):1703-1714. PMID 30635283.

    Clinical pattern (early Mycosis Fungoides):
    - Chronic, persistent patches/plaques that do NOT respond to topical steroids
    - Itchy, scaly, eczema-like lesions — key: chronic (months to years)
    - Buttocks, trunk, sun-protected areas (bathing suit distribution)
    - Age > 40 (median diagnosis age ~55-60)
    - Can mimic eczema or psoriasis for years

    Rule fires if: chronic itch + non-responsive history implied by "changed" +
    age > 40 + trunk/buttock site + scaly/plaque-like.
    """
    chronic_itch = p.itch is True and p.changed is True
    trunk_protected = p.body_site and any(
        s in str(p.body_site).upper()
        for s in ['TRUNK', 'BACK', 'CHEST', 'ABDOMEN', 'BUTTOCK', 'THIGH']
    )
    middle_aged = p.age is not None and p.age > 40
    long_standing = p.grew is True and p.changed is True

    criteria_met = []
    if chronic_itch:      criteria_met.append("Chronic itch with changing appearance")
    if trunk_protected:   criteria_met.append(f"Trunk/sun-protected site ({p.body_site})")
    if middle_aged:       criteria_met.append(f"Age > 40 (age={p.age:.0f})")
    if long_standing:     criteria_met.append("Long-standing, evolving lesion")

    if len(criteria_met) >= 3:
        return {
            "cancer_type": "Cutaneous T-Cell Lymphoma / Mycosis Fungoides (CTCL)",
            "criteria":    criteria_met,
            "source": (
                "Willemze et al. Blood 2019 — WHO-EORTC 2018 classification; "
                "Mycosis Fungoides clinical criteria"
            ),
            "message": (
                "Chronic itchy, evolving plaque on trunk/sun-protected area in patient > 40. "
                "CTCL mimics eczema for years — biopsy required for diagnosis."
            )
        }
    return None


def _rule_sebaceous_carcinoma(p: PatientData) -> Optional[dict]:
    """
    Sebaceous Carcinoma

    Source: Mulay K et al. "Sebaceous carcinoma: a comprehensive review."
    Indian J Ophthalmol. 2013;61(7):371-380. PMID 23942226.
    Rao NA et al. "Sebaceous carcinomas of the eyelid." Arch Ophthalmol. 1982.

    Clinical pattern:
    - Periocular (eyelid) most common site — can mimic chalazion or blepharitis
    - Also: head, neck, trunk (extraocular)
    - Older adults (> 60)
    - Painless, firm, yellow/pink nodule that may ulcerate
    - Eyelid: loss of lashes, thickening of lid margin
    - Key distinguishing feature: periocular site + age + not responding to treatment

    Rule fires if: periocular/eyelid site OR head/neck in patient > 60 + raised nodule.
    """
    periocular = p.body_site and any(
        s in str(p.body_site).upper()
        for s in ['EYE', 'EYELID', 'PERIOCULAR', 'LID']
    )
    head_neck_elderly = (
        p.age is not None and p.age > 60
        and p.body_site and any(
            s in str(p.body_site).upper()
            for s in ['FACE', 'HEAD', 'NECK', 'SCALP', 'EAR', 'NOSE']
        )
    )
    raised_painless = p.elevation is True and (p.hurt is False or p.hurt is None)

    if periocular and raised_painless:
        return {
            "cancer_type": "Sebaceous Carcinoma",
            "criteria":    [
                f"Periocular/eyelid site ({p.body_site})",
                "Raised, painless nodule",
            ],
            "source": "Mulay et al. Indian J Ophthalmol 2013; Rao et al. Arch Ophthalmol 1982",
            "message": (
                "Raised nodule on periocular/eyelid region. "
                "Sebaceous carcinoma commonly mimics chalazion — biopsy required."
            )
        }

    if head_neck_elderly and raised_painless:
        return {
            "cancer_type": "Sebaceous Carcinoma (extraocular)",
            "criteria":    [
                f"Head/neck site in patient > 60 (age={p.age:.0f})",
                "Raised, painless nodule",
            ],
            "source": "Mulay et al. Indian J Ophthalmol 2013",
            "message": (
                "Raised painless nodule on head/neck in elderly patient. "
                "Extraocular sebaceous carcinoma — biopsy required."
            )
        }
    return None


def _rule_angiosarcoma(p: PatientData) -> Optional[dict]:
    """
    Cutaneous Angiosarcoma

    Source: Young RJ et al. "Angiosarcoma." Lancet Oncol. 2010;11(10):983-991.
    PMID 20537949.
    Pawlik TM et al. "Cutaneous angiosarcoma of the scalp." Cancer. 2003.

    Clinical pattern:
    - Scalp/face of elderly patients (> 65) — most common form
    - Bruise-like, violaceous/purple/blue macules or plaques
    - Ill-defined borders, can be multifocal
    - May bleed spontaneously
    - Key: scalp + elderly + bruise-like purple lesion + bleeding

    Secondary angiosarcoma (post-radiation or chronic lymphoedema):
    - History of radiation to chest wall (breast cancer treatment)
    - Violaceous lesion in the radiation field

    Rule fires if: scalp/face site + age > 65 + purple/blue/bruise color
    OR bleeding + violaceous color at any age.
    """
    scalp_face = p.body_site and any(
        s in str(p.body_site).upper()
        for s in ['SCALP', 'FACE', 'HEAD', 'FOREHEAD', 'TEMPLE']
    )
    elderly = p.age is not None and p.age > 65
    bruise_color = p.lesion_color and any(
        c in str(p.lesion_color).lower()
        for c in ['purple', 'violet', 'blue', 'bruise', 'violaceous', 'dark']
    )
    bleeding = p.bleed is True

    if scalp_face and elderly and bruise_color:
        return {
            "cancer_type": "Cutaneous Angiosarcoma",
            "criteria":    [
                f"Scalp/face site ({p.body_site})",
                f"Elderly patient (age={p.age:.0f})",
                f"Bruise-like/violaceous color ({p.lesion_color})"
            ],
            "source": (
                "Young et al. Lancet Oncol 2010; "
                "Pawlik et al. Cancer 2003 — scalp angiosarcoma pattern"
            ),
            "message": (
                "Bruise-like violaceous lesion on scalp/face in elderly patient. "
                "Cutaneous angiosarcoma has a poor prognosis — urgent referral required."
            )
        }

    if bruise_color and bleeding:
        return {
            "cancer_type": "Cutaneous Angiosarcoma (possible)",
            "criteria":    [
                f"Bruise-like/violaceous color ({p.lesion_color})",
                "Spontaneous bleeding"
            ],
            "source": "Young et al. Lancet Oncol 2010",
            "message": (
                "Bleeding violaceous lesion. Angiosarcoma should be excluded — "
                "urgent dermatology referral."
            )
        }
    return None


# ---------------------------------------------------------------------------
# Main public API
# ---------------------------------------------------------------------------

RULES = [
    _rule_merkel_cell,
    _rule_dfsp,
    _rule_kaposi_sarcoma,
    _rule_ctcl,
    _rule_sebaceous_carcinoma,
    _rule_angiosarcoma,
]

RARE_CANCER_NAMES = [
    "Merkel Cell Carcinoma",
    "Dermatofibrosarcoma Protuberans (DFSP)",
    "Kaposi Sarcoma",
    "Cutaneous T-Cell Lymphoma (CTCL)",
    "Sebaceous Carcinoma",
    "Angiosarcoma",
]

# Rules with no real sourced clinical pattern — NOT implemented, documented here
NOT_IMPLEMENTED_RULES = []   # all 6 are now implemented with sourced patterns


def check_red_flags(patient_data: dict) -> dict:
    """
    Run all red-flag rules against patient questionnaire data.

    Args:
        patient_data: dict with fields matching PatientData dataclass.
                      Unknown fields are stored in .extra and ignored.

    Returns:
        {
            "flags":               list of triggered flag dicts,
            "force_urgent_referral": bool,
            "risk_category":       str (RiskCategory constant),
            "flag_summary":        human-readable summary string,
            "n_rules_checked":     int,
        }
    """
    p     = PatientData.from_dict(patient_data)
    flags = []

    for rule_fn in RULES:
        try:
            result = rule_fn(p)
            if result is not None:
                flags.append(result)
        except Exception as e:
            # Never crash the safety layer — log and continue
            flags.append({
                "cancer_type": f"Rule error ({rule_fn.__name__})",
                "message":     f"Rule evaluation failed: {e}",
                "source":      "internal error",
            })

    triggered         = len(flags) > 0
    risk_category     = RiskCategory.URGENT_REFERRAL if triggered else None

    if triggered:
        summary = (
            f"{len(flags)} red flag(s) triggered: "
            + "; ".join(f['cancer_type'] for f in flags)
        )
    else:
        summary = "No red flags triggered."

    return {
        "flags":                flags,
        "force_urgent_referral": triggered,
        "risk_category":        risk_category,
        "flag_summary":         summary,
        "n_rules_checked":      len(RULES),
        "not_implemented":      NOT_IMPLEMENTED_RULES,
    }


def check_low_confidence(
    top_class_probability: float,
    predicted_class: str,
    threshold: float = CONFIDENCE_THRESHOLD,
) -> dict:
    """
    Low-confidence fallback per §8.

    If the model's top-class softmax probability is below `threshold`,
    return "Uncertain — refer to dermatologist" instead of a specific label.

    Note: threshold should be applied to CALIBRATED probabilities (Phase 10.5
    temperature scaling), not raw softmax. Using raw softmax with threshold=0.55
    is the Phase 8 default; re-tune after Phase 10.5 calibration.

    Args:
        top_class_probability: softmax probability of the predicted class
        predicted_class:       the model's top predicted class label
        threshold:             minimum confidence to report a specific prediction

    Returns:
        {
            "confident":           bool,
            "prediction":          str (predicted_class or UNCERTAIN message),
            "risk_category":       str or None,
            "top_probability":     float,
            "threshold_used":      float,
            "calibration_note":    str,
        }
    """
    calibration_note = (
        "Threshold applied to raw softmax (uncalibrated). "
        "Re-tune on calibrated probabilities after Phase 10.5 temperature scaling."
        if threshold == CONFIDENCE_THRESHOLD
        else "Threshold applied to calibrated probabilities."
    )

    if top_class_probability < threshold:
        return {
            "confident":        False,
            "prediction":       RiskCategory.UNCERTAIN,
            "risk_category":    RiskCategory.UNCERTAIN,
            "top_probability":  top_class_probability,
            "threshold_used":   threshold,
            "calibration_note": calibration_note,
        }

    return {
        "confident":        True,
        "prediction":       predicted_class,
        "risk_category":    None,   # determined by CNN output mapping, not here
        "top_probability":  top_class_probability,
        "threshold_used":   threshold,
        "calibration_note": calibration_note,
    }


def tune_confidence_threshold(
    val_probs: list,
    val_labels: list,
    target_uncertain_rate: float = 0.15,
) -> float:
    """
    Tune confidence threshold on validation data.

    Finds the threshold that flags approximately `target_uncertain_rate`
    fraction of val samples as uncertain, as a starting point for
    Phase 10.5 calibration.

    Args:
        val_probs:            list of (top_prob, predicted_class, true_class) tuples
        val_labels:           not used directly (kept for future recall-based tuning)
        target_uncertain_rate: fraction of val samples to flag as uncertain (default 15%)

    Returns:
        tuned threshold float
    """
    import numpy as np
    probs = sorted([p for p, _, _ in val_probs])
    idx   = int(target_uncertain_rate * len(probs))
    tuned = float(probs[idx]) if idx < len(probs) else CONFIDENCE_THRESHOLD
    print(f"  Tuned threshold: {tuned:.4f} "
          f"(flags {target_uncertain_rate:.0%} of val samples as uncertain)")
    return tuned


# ---------------------------------------------------------------------------
# Self-test — run with synthetic inputs to verify rules fire correctly
# ---------------------------------------------------------------------------

def _run_self_tests():
    """
    Smoke test each rule with synthetic inputs designed to trigger it.
    Prints PASS/FAIL for each.
    """
    tests = [
        # (description, patient_data, should_trigger)
        (
            "MCC — classic AEIOU (score 4)",
            {
                "age": 65, "grew_rapidly": True, "hurt": False, "itch": False,
                "immunocompromised": False, "body_site": "FACE", "fitzpatrick": 2,
            },
            "Merkel Cell Carcinoma"
        ),
        (
            "MCC — immunosuppressed young (score 3)",
            {
                "age": 35, "grew": True, "hurt": False, "itch": False,
                "immunocompromised": True, "body_site": "FOREARM", "fitzpatrick": 2,
            },
            "Merkel Cell Carcinoma"
        ),
        (
            "DFSP — trunk young adult slow-growing raised",
            {
                "age": 32, "grew": True, "hurt": False, "elevation": True,
                "body_site": "BACK",
            },
            "Dermatofibrosarcoma Protuberans"
        ),
        (
            "KS epidemic — HIV+ purple lesion",
            {
                "hiv_positive": True, "lesion_color": "purple",
                "age": 38, "body_site": "LEG",
            },
            "Kaposi Sarcoma"
        ),
        (
            "KS classic — elderly male purple lower extremity",
            {
                "age": 72, "sex": "male", "lesion_color": "violet",
                "body_site": "FOOT",
            },
            "Kaposi Sarcoma"
        ),
        (
            "CTCL — chronic itch changing trunk middle-aged",
            {
                "age": 52, "itch": True, "changed": True, "grew": True,
                "body_site": "BACK",
            },
            "Cutaneous T-Cell Lymphoma"
        ),
        (
            "Sebaceous Ca — periocular raised painless",
            {
                "age": 68, "body_site": "EYELID", "elevation": True, "hurt": False,
            },
            "Sebaceous Carcinoma"
        ),
        (
            "Angiosarcoma — scalp elderly bruise-like",
            {
                "age": 72, "body_site": "SCALP", "lesion_color": "violet",
            },
            "Cutaneous Angiosarcoma"
        ),
        (
            "No flags — young healthy benign mole",
            {
                "age": 22, "body_site": "ARM", "grew": False, "itch": False,
                "hurt": False, "bleed": False, "elevation": False,
                "fitzpatrick": 3,
            },
            None  # should NOT trigger
        ),
        (
            "Low confidence fallback — below threshold",
            None,  # handled separately
            "low_confidence"
        ),
    ]

    print("\n" + "="*60)
    print("Phase 8 — Red Flag Self-Tests")
    print("="*60)

    all_passed = True
    for description, patient_data, expected in tests:
        if expected == "low_confidence":
            result = check_low_confidence(0.42, "NV", threshold=0.55)
            passed = not result["confident"]
            print(f"  {'PASS' if passed else 'FAIL'}  [{description}]  "
                  f"confident={result['confident']}")
        else:
            result = check_red_flags(patient_data)
            triggered_types = [f['cancer_type'] for f in result['flags']]

            if expected is None:
                passed = not result["force_urgent_referral"]
            else:
                passed = any(expected in t for t in triggered_types)

            print(f"  {'PASS' if passed else 'FAIL'}  [{description}]")
            if result['flags']:
                for flag in result['flags']:
                    print(f"         → {flag['cancer_type']}")
            if not passed:
                all_passed = False
                if expected is not None:
                    print(f"         EXPECTED: {expected}")
                    print(f"         GOT:      {triggered_types}")

    print("="*60)
    print(f"All tests passed: {all_passed}")
    return all_passed


if __name__ == "__main__":
    passed = _run_self_tests()

    # Demo: full check on a synthetic high-risk patient
    print("\n--- Demo: high-risk MCC patient ---")
    demo = {
        "age": 71, "sex": "male",
        "body_site": "FACE",
        "lesion_color": "red",
        "grew_rapidly": True,
        "hurt": False, "itch": False,
        "immunocompromised": False,
        "fitzpatrick": 1,
        "bleed": False, "elevation": True,
    }
    result = check_red_flags(demo)
    print(f"Force urgent referral: {result['force_urgent_referral']}")
    print(f"Summary: {result['flag_summary']}")
    for flag in result['flags']:
        print(f"  Cancer type: {flag['cancer_type']}")
        print(f"  Criteria:    {flag['criteria']}")
        print(f"  Message:     {flag['message']}")
        print(f"  Source:      {flag['source']}")

    print("\n--- Demo: low-confidence fallback ---")
    conf = check_low_confidence(0.48, "SCC", threshold=0.55)
    print(f"Confident: {conf['confident']}")
    print(f"Prediction: {conf['prediction']}")
    print(f"Note: {conf['calibration_note']}")

    import sys
    sys.exit(0 if passed else 1)
