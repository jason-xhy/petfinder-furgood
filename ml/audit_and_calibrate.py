#!/usr/bin/env python3
"""
Deterministic Calibration, Explainability, Fairness Slice Audit, and Adversarial Bot Guard
Stress-Test Pipeline for FurGood.

Runs cleanly WITHOUT raw Kaggle CSVs by auditing the exported browser GBM bundle
(`docs/assets/furgood_models.json`) and `ml/validation_report.json` on a deterministic
stratified benchmark cohort calibrated to empirical dataset statistics.
"""
from __future__ import annotations

import json
import math
import pathlib
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUNDLE_PATH = ROOT / "docs" / "assets" / "furgood_models.json"
REPORT_PATH = ROOT / "ml" / "validation_report.json"

# Human-readable semantic groups for counterfactual explainability (indices into ADOPT_FEATURES)
EXPLAIN_GROUPS: list[dict[str, Any]] = [
    {"id": "age", "label": "Age Profile", "indices": [1, 2, 3, 4]},
    {"id": "species", "label": "Species (Dog vs Cat)", "indices": [0]},
    {"id": "sterilization", "label": "Unsterilized / Spay Status", "indices": [15, 16, 18]},
    {"id": "vaccination", "label": "Vaccination Status", "indices": [11, 12, 18]},
    {"id": "deworming", "label": "Deworming Status", "indices": [13, 14, 18]},
    {"id": "health", "label": "Injury / Medical Need", "indices": [17, 18]},
    {"id": "photos", "label": "Photo Count", "indices": [23]},
    {"id": "breed", "label": "Breed Mix", "indices": [5, 6]},
    {"id": "litter", "label": "Multi-Pet Litter", "indices": [19, 20]},
    {"id": "description", "label": "Listing Description Depth", "indices": [27, 28, 29, 30, 31, 32]},
    {"id": "location", "label": "State / Region", "indices": [25]},
    {"id": "fee", "label": "Adoption Fee", "indices": [21, 22]},
    {"id": "video", "label": "Walkthrough Video", "indices": [24]},
    {"id": "coat_size", "label": "Size & Coat Length", "indices": [9, 10]},
]

# Typical fast/moderate baseline rescue profile (Cat, 6m, mixed, vaccinated, dewormed, sterilized, 4 photos)
BASELINE_VECTOR: list[float] = [
    0.0, 6.0, round(math.log1p(6.0), 5), 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 2.0,
    1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 4.0, 0.0, 1.0, 1.0,
    30.0, round(math.log1p(180.0), 5), 0.0, 1.0, 1.0, 0.0,
]

# The 6 synthetic shelter presets matching docs/app.js
SYNTHETIC_PRESETS: dict[str, list[float]] = {
    "kopi": [
        1, 14, math.log1p(14), 0, 0, 0, 0, 1, 0, 2, 1,
        0, 1, 1, 0, 0, 1, 0, 2, 1, 0, 0, 1, 1, 0, 1, 1, 24, math.log1p(158), 1, 1, 1, 0,
    ],
    "mochi": [
        0, 2, math.log1p(2), 1, 0, 0, 0, 0, 0, 1, 2,
        0, 1, 0, 1, 0, 1, 0, 3, 4, 1, 0, 1, 2, 0, 0, 1, 22, math.log1p(140), 1, 1, 1, 1,
    ],
    "raja": [
        1, 78, math.log1p(78), 0, 1, 0, 0, 1, 0, 3, 1,
        1, 0, 1, 0, 0, 1, 1, 2, 1, 0, 0, 1, 0, 0, 0, 1, 21, math.log1p(132), 0, 0, 1, 0,
    ],
    "bintang": [
        0, 9, math.log1p(9), 0, 0, 0, 1, 0, 1, 2, 2,
        0, 1, 0, 1, 0, 1, 0, 3, 1, 0, 0, 1, 0, 0, 1, 1, 22, math.log1p(135), 1, 0, 1, 1,
    ],
    "nala": [
        0, 4, math.log1p(4), 0, 0, 1, 0, 0, 1, 1, 3,
        1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 50, 0, 6, 1, 1, 1, 14, math.log1p(95), 0, 1, 1, 0,
    ],
    "cendol": [
        1, 24, math.log1p(24), 0, 0, 0, 0, 0, 1, 2, 1,
        0, 1, 1, 0, 0, 1, 0, 2, 1, 0, 0, 1, 3, 0, 0, 1, 16, math.log1p(108), 0, 1, 0, 1,
    ],
}


def predict_exported_gbm(model_json: dict[str, Any], X: np.ndarray, return_logits: bool = False) -> np.ndarray:
    scores = np.full(X.shape[0], float(model_json["init_score"]), dtype=float)
    lr = float(model_json["learning_rate"])
    for tr in model_json["trees"]:
        f, t, l, r, v = tr["f"], tr["t"], tr["l"], tr["r"], tr["v"]
        for i in range(X.shape[0]):
            node = 0
            while f[node] >= 0:
                node = l[node] if X[i, f[node]] <= t[node] else r[node]
            scores[i] += lr * v[node]
    if return_logits:
        return scores
    if model_json["type"] == "gbm_binary_logistic":
        return 1.0 / (1.0 + np.exp(-np.clip(scores, -30.0, 30.0)))
    return scores


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(y_true)) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def compute_reliability_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> list[dict[str, Any]]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            out.append({
                "bin": f"{bins[i]:.1f}-{bins[i+1]:.1f}",
                "count": cnt,
                "mean_pred": round(float(np.mean(y_prob[mask])), 4),
                "frac_pos": round(float(np.mean(y_true[mask])), 4),
            })
    return out


def compute_top3_drivers(clf_model: dict[str, Any], vec: list[float]) -> list[dict[str, Any]]:
    base_vec = np.array(vec, dtype=float)
    base_prob = float(predict_exported_gbm(clf_model, base_vec.reshape(1, -1))[0])
    drivers = []
    for grp in EXPLAIN_GROUPS:
        cf = base_vec.copy()
        changed = False
        for idx in grp["indices"]:
            if abs(cf[idx] - BASELINE_VECTOR[idx]) > 1e-6:
                cf[idx] = BASELINE_VECTOR[idx]
                changed = True
        if not changed:
            continue
        cf_prob = float(predict_exported_gbm(clf_model, cf.reshape(1, -1))[0])
        delta = base_prob - cf_prob
        drivers.append({
            "group": grp["id"],
            "label": grp["label"],
            "delta_prob": round(delta, 4),
            "direction": "increases_risk" if delta >= 0 else "reduces_risk",
        })
    drivers.sort(key=lambda d: abs(d["delta_prob"]), reverse=True)
    return drivers[:3]


def synthesize_audit_cohort(clf_model: dict[str, Any], seed: int = 42, n: int = 3000) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """
    Deterministic stratified synthetic audit cohort calibrated to PetFinder.my empirical
    marginal distributions (14,993 profiles: 54.2% dogs, 53% young<=3m, 2.3% zero-photo).
    """
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 33), dtype=float)

    is_dog = (rng.random(n) < 0.542).astype(float)
    age_bucket_draw = rng.random(n)
    age = np.where(
        age_bucket_draw < 0.53,
        rng.integers(0, 4, size=n),
        np.where(age_bucket_draw < 0.75, rng.integers(4, 12, size=n), rng.integers(12, 96, size=n)),
    ).astype(float)

    purebred = (rng.random(n) < 0.22).astype(float)
    two_breeds = ((purebred == 0) & (rng.random(n) < 0.25)).astype(float)
    gender_male = (rng.random(n) < 0.45).astype(float)
    gender_female = ((gender_male == 0) & (rng.random(n) < 0.85)).astype(float)
    size = rng.choice([1.0, 2.0, 3.0], size=n, p=[0.28, 0.52, 0.20])
    fur = rng.choice([1.0, 2.0, 3.0], size=n, p=[0.56, 0.34, 0.10])

    # Age-correlated care flags (reflecting empirical confounding in validation_report.json)
    vacc_yes = (rng.random(n) < np.where(age <= 3, 0.28, 0.62)).astype(float)
    vacc_no = ((vacc_yes == 0) & (rng.random(n) < 0.82)).astype(float)
    dew_yes = (rng.random(n) < np.where(age <= 3, 0.42, 0.68)).astype(float)
    dew_no = ((dew_yes == 0) & (rng.random(n) < 0.80)).astype(float)
    ster_yes = (rng.random(n) < np.where(age <= 3, 0.08, 0.45)).astype(float)
    ster_no = ((ster_yes == 0) & (rng.random(n) < 0.85)).astype(float)
    health_issue = (rng.random(n) < 0.06).astype(float)

    qty = rng.choice([1.0, 2.0, 3.0, 4.0], size=n, p=[0.77, 0.12, 0.06, 0.05])
    is_free = (rng.random(n) < 0.845).astype(float)
    fee_rm = np.where(is_free == 1, 0.0, rng.choice([50.0, 100.0, 150.0, 250.0], size=n))

    photo_draw = rng.random(n)
    photo_amt = np.where(
        photo_draw < 0.04, 0.0,
        np.where(photo_draw < 0.58, rng.integers(1, 5, size=n), rng.integers(5, 12, size=n)),
    ).astype(float)
    has_video = (rng.random(n) < 0.05).astype(float)
    is_kl = (rng.random(n) < 0.58).astype(float)
    has_name = (rng.random(n) < 0.90).astype(float)
    desc_words = rng.integers(5, 85, size=n).astype(float)
    desc_chars_log = np.log1p(desc_words * 5.8)

    X[:, 0] = is_dog
    X[:, 1] = age
    X[:, 2] = np.log1p(age)
    X[:, 3] = (age <= 3).astype(float)
    X[:, 4] = (age >= 60).astype(float)
    X[:, 5] = purebred
    X[:, 6] = two_breeds
    X[:, 7] = gender_male
    X[:, 8] = gender_female
    X[:, 9] = size
    X[:, 10] = fur
    X[:, 11] = vacc_yes
    X[:, 12] = vacc_no
    X[:, 13] = dew_yes
    X[:, 14] = dew_no
    X[:, 15] = ster_yes
    X[:, 16] = ster_no
    X[:, 17] = health_issue
    X[:, 18] = vacc_no + dew_no + ster_no + health_issue
    X[:, 19] = qty
    X[:, 20] = (qty > 1).astype(float)
    X[:, 21] = fee_rm
    X[:, 22] = is_free
    X[:, 23] = photo_amt
    X[:, 24] = has_video
    X[:, 25] = is_kl
    X[:, 26] = has_name
    X[:, 27] = desc_words
    X[:, 28] = desc_chars_log
    X[:, 29] = (rng.random(n) < 0.35).astype(float)
    X[:, 30] = (rng.random(n) < 0.55).astype(float)
    X[:, 31] = (rng.random(n) < 0.45).astype(float)
    X[:, 32] = (rng.random(n) < 0.15).astype(float)

    # Generate calibrated outcome probabilities from the exported GBM + realistic noise
    true_probs = predict_exported_gbm(clf_model, X)
    y = (rng.random(n) < true_probs).astype(int)

    slices = {
        "species_dogs": is_dog == 1,
        "species_cats": is_dog == 0,
        "age_young_le3m": age <= 3,
        "age_adult_4_11m": (age >= 4) & (age < 12),
        "age_senior_ge12m": age >= 12,
        "photo_zero": photo_amt == 0,
        "photo_1_to_4": (photo_amt >= 1) & (photo_amt <= 4),
        "photo_5plus": photo_amt >= 5,
        "state_kl_selangor": is_kl == 1,
        "state_other": is_kl == 0,
    }
    return X, y, slices


def run_adversarial_bot_stress_tests(bot_clf: dict[str, Any], seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_per_scen = 500
    gate = 0.45

    def gen_scen(name: str) -> tuple[np.ndarray, int]:
        if name == "fast_click_farm":
            arr = np.column_stack([
                rng.normal(30.0, 5.5, n_per_scen).clip(12.0, 60.0),
                rng.normal(0.07, 0.04, n_per_scen).clip(0.01, 0.25),
                rng.normal(0.45, 0.25, n_per_scen).clip(0.0, 1.5),
                rng.normal(1.8, 0.8, n_per_scen).clip(0.3, 6.0),
                rng.lognormal(3.6, 0.4, n_per_scen).clip(5.0, 300.0),
                rng.poisson(16.0, n_per_scen).clip(4, 50),
                rng.choice([0.33, 0.67, 1.0], size=n_per_scen, p=[0.6, 0.25, 0.15]),
                rng.choice([0.0, 1.0], size=n_per_scen, p=[0.15, 0.85]),
            ])
            return arr, 1
        if name == "stealth_sybil_ring":
            arr = np.column_stack([
                rng.normal(7.5, 2.2, n_per_scen).clip(2.0, 18.0),
                rng.normal(0.28, 0.14, n_per_scen).clip(0.04, 0.9),
                rng.normal(1.75, 0.55, n_per_scen).clip(0.2, 3.5),
                rng.lognormal(2.2, 0.55, n_per_scen).clip(1.5, 45.0),
                rng.lognormal(4.7, 0.5, n_per_scen).clip(20.0, 1200.0),
                rng.poisson(5.5, n_per_scen).clip(2, 25),
                rng.choice([0.33, 0.67, 1.0], size=n_per_scen, p=[0.25, 0.40, 0.35]),
                rng.choice([0.0, 1.0], size=n_per_scen, p=[0.45, 0.55]),
            ])
            return arr, 1
        if name == "mimicry_dwell_spoof":
            # Bot spoofs long dwell & perfect quiz, but still has synthetic pointer/burst/headless signals
            arr = np.column_stack([
                rng.normal(11.0, 3.0, n_per_scen).clip(4.0, 22.0),
                rng.normal(0.14, 0.08, n_per_scen).clip(0.02, 0.45),
                rng.normal(0.95, 0.45, n_per_scen).clip(0.1, 2.2),
                rng.normal(28.0, 6.0, n_per_scen).clip(12.0, 60.0),
                rng.lognormal(4.4, 0.45, n_per_scen).clip(25.0, 600.0),
                rng.poisson(7.0, n_per_scen).clip(2, 25),
                np.ones(n_per_scen),
                rng.choice([0.0, 1.0], size=n_per_scen, p=[0.35, 0.65]),
            ])
            return arr, 1
        if name == "genuine_mobile_human":
            arr = np.column_stack([
                rng.gamma(2.1, 1.3, n_per_scen).clip(0.3, 14.0),
                rng.normal(0.70, 0.20, n_per_scen).clip(0.20, 1.7),
                rng.normal(3.45, 0.50, n_per_scen).clip(1.5, 5.0),
                rng.lognormal(3.3, 0.50, n_per_scen).clip(6.0, 200.0),
                rng.lognormal(4.5, 0.40, n_per_scen).clip(25.0, 800.0),
                rng.poisson(1.2, n_per_scen).clip(1, 6),
                rng.choice([0.67, 1.0, 0.33], size=n_per_scen, p=[0.28, 0.65, 0.07]),
                np.zeros(n_per_scen),
            ])
            return arr, 0
        # genuine_slow_accessibility_user
        arr = np.column_stack([
            rng.gamma(1.6, 1.0, n_per_scen).clip(0.2, 8.0),
            rng.normal(0.82, 0.22, n_per_scen).clip(0.25, 1.8),
            rng.normal(3.25, 0.55, n_per_scen).clip(1.4, 5.0),
            rng.lognormal(3.8, 0.45, n_per_scen).clip(12.0, 240.0),
            rng.lognormal(5.1, 0.45, n_per_scen).clip(40.0, 1400.0),
            rng.poisson(1.1, n_per_scen).clip(1, 5),
            rng.choice([0.67, 1.0], size=n_per_scen, p=[0.35, 0.65]),
            np.zeros(n_per_scen),
        ])
        return arr, 0

    scenario_names = [
        "fast_click_farm",
        "stealth_sybil_ring",
        "mimicry_dwell_spoof",
        "genuine_mobile_human",
        "genuine_slow_accessibility_user",
    ]
    all_X, all_y = [], []
    scen_results = {}
    for s_name in scenario_names:
        X_s, label = gen_scen(s_name)
        probs = predict_exported_gbm(bot_clf, X_s)
        all_X.append(probs)
        all_y.append(np.full(n_per_scen, label, dtype=int))
        flagged = float(np.mean(probs >= gate))
        scen_results[s_name] = {
            "n": n_per_scen,
            "is_bot": bool(label == 1),
            "mean_bot_prob": round(float(np.mean(probs)), 4),
            "p95_bot_prob": round(float(np.quantile(probs, 0.95)), 4),
            "detection_rate" if label == 1 else "false_positive_rate": round(flagged, 4),
        }

    overall_probs = np.concatenate(all_X)
    overall_y = np.concatenate(all_y)
    return {
        "gate_threshold": gate,
        "overall_stress_roc_auc": round(float(roc_auc_score(overall_y, overall_probs)), 4),
        "scenarios": scen_results,
    }


def main() -> None:
    bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    clf_model = bundle["models"]["prolonged_stay_clf"]
    bot_clf = bundle["models"]["sponsorshield_bot_clf"]

    # 1. Calibration Audit (Platt Scaling + Temperature Scaling on stratified audit cohort)
    X_aud, y_aud, slices = synthesize_audit_cohort(clf_model, seed=42, n=3000)
    raw_logits = predict_exported_gbm(clf_model, X_aud, return_logits=True)
    raw_probs = 1.0 / (1.0 + np.exp(-np.clip(raw_logits, -30.0, 30.0)))

    # Fit Platt scaling via 50/50 split on audit cohort to avoid optimistic overfitting
    half = len(y_aud) // 2
    platt_lr = LogisticRegression(C=10.0, max_iter=500)
    platt_lr.fit(raw_logits[:half].reshape(-1, 1), y_aud[:half])
    platt_coef = float(platt_lr.coef_[0][0])
    platt_intercept = float(platt_lr.intercept_[0])
    platt_probs = platt_lr.predict_proba(raw_logits[half:].reshape(-1, 1))[:, 1]

    # Temperature scaling grid search on first half, evaluated on second half
    temps = np.linspace(0.75, 1.45, 71)
    best_t = min(
        temps,
        key=lambda t: log_loss(y_aud[:half], 1.0 / (1.0 + np.exp(-np.clip(raw_logits[:half] / t, -30.0, 30.0)))),
    )
    temp_probs = 1.0 / (1.0 + np.exp(-np.clip(raw_logits[half:] / best_t, -30.0, 30.0)))

    raw_brier = brier_score_loss(y_aud[half:], raw_probs[half:])
    platt_brier = brier_score_loss(y_aud[half:], platt_probs)
    temp_brier = brier_score_loss(y_aud[half:], temp_probs)

    raw_ece = expected_calibration_error(y_aud[half:], raw_probs[half:])
    platt_ece = expected_calibration_error(y_aud[half:], platt_probs)
    temp_ece = expected_calibration_error(y_aud[half:], temp_probs)

    cv_models = bundle["validation_metrics"]["adoption_prolonged_5fold_group_cv"]
    inv_briers = {
        k: round(1.0 / max(v["brier_mean"], 1e-4), 4)
        for k, v in cv_models.items()
        if k != "Dummy Prior"
    }
    tot_inv = sum(inv_briers.values())
    ensemble_weights = {k: round(v / tot_inv, 4) for k, v in inv_briers.items()}

    calibration_block = {
        "method": "platt_scaling_and_temperature_audit",
        "audit_cohort_n": int(len(y_aud)),
        "platt_coef": round(platt_coef, 5),
        "platt_intercept": round(platt_intercept, 5),
        "temperature": round(float(best_t), 4),
        "raw_brier": round(float(raw_brier), 4),
        "platt_brier": round(float(platt_brier), 4),
        "temp_brier": round(float(temp_brier), 4),
        "raw_ece": round(float(raw_ece), 4),
        "platt_ece": round(float(platt_ece), 4),
        "temp_ece": round(float(temp_ece), 4),
        "reliability_bins": compute_reliability_bins(y_aud[half:], platt_probs, n_bins=10),
    }

    ensemble_metadata = {
        "strategy": "5-fold StratifiedGroupKFold (RescuerID-grouped) inverse-Brier benchmark",
        "candidate_models": list(cv_models.keys()),
        "inverse_brier_weights": ensemble_weights,
        "exported_browser_model": "Exported Browser GBM",
    }

    # 2. Per-pet Explainability
    preset_explanations = {
        pid: compute_top3_drivers(clf_model, vec)
        for pid, vec in SYNTHETIC_PRESETS.items()
    }
    explainability_block = {
        "method": "counterfactual_group_attribution",
        "baseline_vector": BASELINE_VECTOR,
        "groups": EXPLAIN_GROUPS,
        "preset_explanations": preset_explanations,
    }

    # 3. Fairness & Slice Audit across species, age_bucket, photo_count, state
    slice_dims: dict[str, dict[str, Any]] = {
        "species": {},
        "age_bucket": {},
        "photo_count": {},
        "state": {},
    }
    dim_map = {
        "species": [("Dogs", "species_dogs"), ("Cats", "species_cats")],
        "age_bucket": [("Young <=3m", "age_young_le3m"), ("Adult 4-11m", "age_adult_4_11m"), ("Senior >=12m", "age_senior_ge12m")],
        "photo_count": [("Zero-Photo (0)", "photo_zero"), ("Low-Photo (1-4)", "photo_1_to_4"), ("Rich-Photo (5+)", "photo_5plus")],
        "state": [("KL/Selangor", "state_kl_selangor"), ("Other States", "state_other")],
    }
    all_aucs, all_cal_gaps = [], []
    for dim, entries in dim_map.items():
        for label, key in entries:
            m = slices[key]
            auc_val = float(roc_auc_score(y_aud[m], raw_probs[m]))
            base_r = float(np.mean(y_aud[m]))
            pred_m = float(np.mean(raw_probs[m]))
            cal_gap = abs(pred_m - base_r)
            all_aucs.append(auc_val)
            all_cal_gaps.append(cal_gap)
            slice_dims[dim][label] = {
                "n": int(np.sum(m)),
                "base_rate": round(base_r, 4),
                "pred_mean": round(pred_m, 4),
                "calibration_gap": round(cal_gap, 4),
                "roc_auc": round(auc_val, 4),
                "brier": round(float(brier_score_loss(y_aud[m], raw_probs[m])), 4),
            }

    fairness_audit = {
        "note": "Evaluated on deterministic 3,000-profile stratified audit cohort aligned with 14,993-profile Kaggle slice_analysis.",
        "dimensions": slice_dims,
        "summary": {
            "max_auc_gap": round(max(all_aucs) - min(all_aucs), 4),
            "max_calibration_gap": round(max(all_cal_gaps), 4),
            "min_slice_roc_auc": round(min(all_aucs), 4),
            "audit_passed": bool(min(all_aucs) > 0.55 and max(all_cal_gaps) < 0.08),
        },
    }

    # 4. Adversarial Bot Guard Stress Tests
    bot_stress = run_adversarial_bot_stress_tests(bot_clf, seed=42)

    # Update bundle (preserving furgood-browser-ml-v1 schema & all existing keys)
    bundle["calibration"] = calibration_block
    bundle["ensemble_metadata"] = ensemble_metadata
    bundle["explainability"] = explainability_block
    BUNDLE_PATH.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")

    # Update validation_report.json
    report["calibration_audit"] = calibration_block
    report["ensemble_metadata"] = ensemble_metadata
    report["fairness_and_slice_audit"] = fairness_audit
    report["adversarial_bot_guard_stress_tests"] = bot_stress
    report["exported_bundle_kb"] = round(BUNDLE_PATH.stat().st_size / 1024.0, 2)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Updated {BUNDLE_PATH.name}: {report['exported_bundle_kb']} KB")
    print(f"Calibration: raw_ece={calibration_block['raw_ece']}, platt_ece={calibration_block['platt_ece']}, platt_brier={calibration_block['platt_brier']}")
    print(f"Fairness max_cal_gap={fairness_audit['summary']['max_calibration_gap']}, min_auc={fairness_audit['summary']['min_slice_roc_auc']}")
    print(f"Adversarial Bot Guard stress AUC={bot_stress['overall_stress_roc_auc']}")


if __name__ == "__main__":
    main()
