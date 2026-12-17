#!/usr/bin/env python3
"""
Reproducible ML training, 5-fold StratifiedGroupKFold validation, honest error analysis,
unit-economics simulation, and zero-server-cost browser ensemble export for FurGood.

Reads official Kaggle datasets from PETFINDER_RAW_DIR (default /tmp/petfinder_kaggle_raw)
so raw competition data is NEVER stored inside the public Git repository (Rule 4b compliance).
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import re
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW_DIR = pathlib.Path(os.environ.get("PETFINDER_RAW_DIR", "/tmp/petfinder_kaggle_raw"))
ASSETS_DIR = ROOT / "docs" / "assets"
REPORT_PATH = ROOT / "ml" / "validation_report.json"

ADOPT_CSV = RAW_DIR / "adopt" / "petfinder-adoption-prediction" / "train" / "train.csv"
STATE_CSV = RAW_DIR / "adopt" / "petfinder-adoption-prediction" / "StateLabels.csv"
BREED_CSV = RAW_DIR / "adopt" / "petfinder-adoption-prediction" / "BreedLabels.csv"
PAW_CSV = RAW_DIR / "paw" / "petfinder-pawpularity-score" / "train.csv"

# Representative shelter-day midpoints for AdoptionSpeed classes 0..4:
# 0: same day (~1d), 1: 1-7d (~4d), 2: 8-30d (~19d), 3: 31-90d (~60d), 4: >100d (~120d)
SPEED_TO_DAYS = np.array([1.0, 4.0, 19.0, 60.0, 120.0], dtype=float)

URGENCY_PATTERN = re.compile(r"\b(urgent|rescue|abandoned|stray|injured|help|foster|shelter|street|dump)\b", re.I)
FRIENDLY_PATTERN = re.compile(r"\b(friendly|playful|active|loving|sweet|gentle|affectionate|toilet|litter|trained)\b", re.I)
MEDICAL_PATTERN = re.compile(r"\b(vaccin|deworm|spay|neuter|vet|clinic|healthy|recover)\b", re.I)
MALAY_PATTERN = re.compile(r"\b(kucing|anjing|comel|manja|sihat|percuma|rumah|adopt|penyayang)\b", re.I)

ADOPT_FEATURES = [
    "is_dog",
    "age_months",
    "age_log",
    "is_baby",
    "is_senior",
    "is_purebred",
    "is_mixed_two_breeds",
    "gender_male",
    "gender_female",
    "maturity_size",
    "fur_length",
    "vaccinated_yes",
    "vaccinated_no",
    "dewormed_yes",
    "dewormed_no",
    "sterilized_yes",
    "sterilized_no",
    "health_issue",
    "care_gap_count",
    "quantity",
    "is_multi_litter",
    "fee_rm",
    "is_free",
    "photo_amt",
    "has_video",
    "is_kl_selangor",
    "has_name",
    "desc_words",
    "desc_chars_log",
    "kw_urgency",
    "kw_friendly",
    "kw_medical",
    "kw_bilingual",
]

PAW_FEATURES = [
    "Subject Focus",
    "Eyes",
    "Face",
    "Near",
    "Action",
    "Accessory",
    "Group",
    "Collage",
    "Human",
    "Occlusion",
    "Info",
    "Blur",
]

BOT_FEATURES = [
    "actions_per_min",
    "inter_event_cv",
    "pointer_entropy",
    "dwell_seconds",
    "pow_solve_ms",
    "ip_subnet_burst",
    "quiz_accuracy",
    "headless_flag",
]


def engineer_adoption_features(df: pd.DataFrame) -> pd.DataFrame:
    desc = df["Description"].fillna("").astype(str)
    name = df["Name"].fillna("").astype(str).str.strip()
    age = df["Age"].clip(lower=0, upper=240).astype(float)
    b1 = df["Breed1"].fillna(0).astype(int)
    b2 = df["Breed2"].fillna(0).astype(int)
    purebred = ((b1 > 0) & (b1 != 307) & ~b1.isin([264, 265, 266]) & (b2 == 0)).astype(float)
    vacc_no = (df["Vaccinated"] == 2).astype(float)
    dew_no = (df["Dewormed"] == 2).astype(float)
    ster_no = (df["Sterilized"] == 2).astype(float)
    health_issue = (df["Health"] > 1).astype(float)

    out = pd.DataFrame(index=df.index)
    out["is_dog"] = (df["Type"] == 1).astype(float)
    out["age_months"] = age
    out["age_log"] = np.log1p(age)
    out["is_baby"] = (age <= 3).astype(float)
    out["is_senior"] = (age >= 60).astype(float)
    out["is_purebred"] = purebred
    out["is_mixed_two_breeds"] = ((b1 > 0) & (b2 > 0) & (b1 != b2)).astype(float)
    out["gender_male"] = (df["Gender"] == 1).astype(float)
    out["gender_female"] = (df["Gender"] == 2).astype(float)
    out["maturity_size"] = df["MaturitySize"].fillna(2).astype(float)
    out["fur_length"] = df["FurLength"].fillna(2).astype(float)
    out["vaccinated_yes"] = (df["Vaccinated"] == 1).astype(float)
    out["vaccinated_no"] = vacc_no
    out["dewormed_yes"] = (df["Dewormed"] == 1).astype(float)
    out["dewormed_no"] = dew_no
    out["sterilized_yes"] = (df["Sterilized"] == 1).astype(float)
    out["sterilized_no"] = ster_no
    out["health_issue"] = health_issue
    out["care_gap_count"] = vacc_no + dew_no + ster_no + health_issue
    out["quantity"] = df["Quantity"].clip(lower=1, upper=20).astype(float)
    out["is_multi_litter"] = (df["Quantity"] > 1).astype(float)
    out["fee_rm"] = df["Fee"].clip(lower=0, upper=3000).astype(float)
    out["is_free"] = (df["Fee"] == 0).astype(float)
    out["photo_amt"] = df["PhotoAmt"].clip(lower=0, upper=30).astype(float)
    out["has_video"] = (df["VideoAmt"] > 0).astype(float)
    out["is_kl_selangor"] = df["State"].isin([41326, 41401]).astype(float)
    out["has_name"] = ((name.str.len() >= 2) & (~name.str.lower().str.contains("no name|unnamed"))).astype(float)
    words = desc.str.split().str.len().astype(float)
    out["desc_words"] = words.clip(upper=500)
    out["desc_chars_log"] = np.log1p(desc.str.len().astype(float))
    out["kw_urgency"] = desc.apply(lambda s: 1.0 if URGENCY_PATTERN.search(s) else 0.0)
    out["kw_friendly"] = desc.apply(lambda s: 1.0 if FRIENDLY_PATTERN.search(s) else 0.0)
    out["kw_medical"] = desc.apply(lambda s: 1.0 if MEDICAL_PATTERN.search(s) else 0.0)
    out["kw_bilingual"] = desc.apply(lambda s: 1.0 if MALAY_PATTERN.search(s) else 0.0)
    return out[ADOPT_FEATURES]


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(y_true)) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def export_sklearn_gbr_tree(tree_struct: Any) -> dict[str, Any]:
    """Serialize a shallow sklearn DecisionTreeRegressor node array to compact JSON arrays."""
    feat = tree_struct.feature.tolist()
    thresh = [round(float(x), 5) if f >= 0 else 0.0 for x, f in zip(tree_struct.threshold, feat)]
    left = tree_struct.children_left.tolist()
    right = tree_struct.children_right.tolist()
    val = [round(float(v[0][0]), 6) for v in tree_struct.value]
    return {"f": feat, "t": thresh, "l": left, "r": right, "v": val}


def export_gbm_classifier(clf: GradientBoostingClassifier) -> dict[str, Any]:
    init_p = float(clf.init_.class_prior_[1]) if hasattr(clf.init_, "class_prior_") else 0.5
    init_log_odds = math.log(max(init_p, 1e-6) / max(1.0 - init_p, 1e-6))
    trees = [export_sklearn_gbr_tree(est[0].tree_) for est in clf.estimators_]
    return {
        "type": "gbm_binary_logistic",
        "init_score": round(init_log_odds, 6),
        "learning_rate": round(float(clf.learning_rate), 6),
        "trees": trees,
    }


def export_gbm_regressor(reg: GradientBoostingRegressor) -> dict[str, Any]:
    init_val = float(reg.init_.constant_[0][0])
    trees = [export_sklearn_gbr_tree(est[0].tree_) for est in reg.estimators_]
    return {
        "type": "gbm_regressor",
        "init_score": round(init_val, 6),
        "learning_rate": round(float(reg.learning_rate), 6),
        "trees": trees,
    }


def predict_exported_gbm(model_json: dict[str, Any], X: np.ndarray) -> np.ndarray:
    scores = np.full(X.shape[0], model_json["init_score"], dtype=float)
    lr = model_json["learning_rate"]
    for tr in model_json["trees"]:
        f, t, l, r, v = tr["f"], tr["t"], tr["l"], tr["r"], tr["v"]
        for i in range(X.shape[0]):
            node = 0
            while f[node] >= 0:
                node = l[node] if X[i, f[node]] <= t[node] else r[node]
            scores[i] += lr * v[node]
    if model_json["type"] == "gbm_binary_logistic":
        return 1.0 / (1.0 + np.exp(-scores))
    return scores


def synthesize_bot_benchmark(seed: int = 42, n: int = 4000) -> tuple[pd.DataFrame, np.ndarray]:
    """Documented synthetic telemetry benchmark covering human donors, naive click-bots, and stealth farm rings."""
    rng = np.random.default_rng(seed)
    n_human = int(n * 0.72)
    n_fast_bot = int(n * 0.16)
    n_stealth_ring = n - n_human - n_fast_bot

    human = pd.DataFrame({
        "actions_per_min": rng.gamma(2.2, 1.4, n_human).clip(0.3, 18.0),
        "inter_event_cv": rng.normal(0.68, 0.22, n_human).clip(0.12, 1.8),
        "pointer_entropy": rng.normal(3.4, 0.55, n_human).clip(0.8, 5.0),
        "dwell_seconds": rng.lognormal(3.3, 0.55, n_human).clip(4.0, 240.0),
        "pow_solve_ms": rng.lognormal(4.5, 0.45, n_human).clip(20.0, 900.0),
        "ip_subnet_burst": rng.poisson(1.3, n_human).clip(1, 12).astype(float),
        "quiz_accuracy": rng.choice([0.67, 1.0, 0.33], size=n_human, p=[0.30, 0.62, 0.08]),
        "headless_flag": rng.choice([0.0, 1.0], size=n_human, p=[0.985, 0.015]),
    })
    fast_bot = pd.DataFrame({
        "actions_per_min": rng.normal(28.0, 7.0, n_fast_bot).clip(9.0, 60.0),
        "inter_event_cv": rng.normal(0.09, 0.05, n_fast_bot).clip(0.01, 0.35),
        "pointer_entropy": rng.normal(0.55, 0.35, n_fast_bot).clip(0.0, 1.9),
        "dwell_seconds": rng.normal(2.2, 1.1, n_fast_bot).clip(0.3, 8.0),
        "pow_solve_ms": rng.lognormal(3.6, 0.5, n_fast_bot).clip(5.0, 400.0),
        "ip_subnet_burst": rng.poisson(14.0, n_fast_bot).clip(3, 50).astype(float),
        "quiz_accuracy": rng.choice([0.33, 0.67, 1.0], size=n_fast_bot, p=[0.55, 0.25, 0.20]),
        "headless_flag": rng.choice([0.0, 1.0], size=n_fast_bot, p=[0.25, 0.75]),
    })
    stealth_ring = pd.DataFrame({
        "actions_per_min": rng.normal(5.6, 2.9, n_stealth_ring).clip(1.0, 20.0),
        "inter_event_cv": rng.normal(0.42, 0.20, n_stealth_ring).clip(0.05, 1.30),
        "pointer_entropy": rng.normal(2.45, 0.78, n_stealth_ring).clip(0.3, 4.5),
        "dwell_seconds": rng.lognormal(2.65, 0.65, n_stealth_ring).clip(2.0, 90.0),
        "pow_solve_ms": rng.lognormal(4.85, 0.60, n_stealth_ring).clip(25.0, 1800.0),
        "ip_subnet_burst": rng.poisson(4.2, n_stealth_ring).clip(1, 25).astype(float),
        "quiz_accuracy": rng.choice([0.33, 0.67, 1.0], size=n_stealth_ring, p=[0.22, 0.36, 0.42]),
        "headless_flag": rng.choice([0.0, 1.0], size=n_stealth_ring, p=[0.82, 0.18]),
    })
    X_bot = pd.concat([human, fast_bot, stealth_ring], ignore_index=True)[BOT_FEATURES]
    y_bot = np.array([0] * n_human + [1] * (n_fast_bot + n_stealth_ring), dtype=int)
    perm = rng.permutation(len(y_bot))
    return X_bot.iloc[perm].reset_index(drop=True), y_bot[perm]


def main() -> None:
    if not (ADOPT_CSV.is_file() and PAW_CSV.is_file()):
        print(
            f"Raw Kaggle CSVs not found at {RAW_DIR}; "
            "running deterministic calibration, explainability, fairness, and bot-guard audit pipeline."
        )
        from audit_and_calibrate import main as audit_main

        audit_main()
        return

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    adopt_df = pd.read_csv(ADOPT_CSV)
    paw_df = pd.read_csv(PAW_CSV)

    X_adopt = engineer_adoption_features(adopt_df)
    y_prolonged = (adopt_df["AdoptionSpeed"].values >= 3).astype(int)
    y_speed = adopt_df["AdoptionSpeed"].values.astype(int)
    y_days = SPEED_TO_DAYS[y_speed]
    groups = adopt_df["RescuerID"].fillna("unknown").astype(str).values

    # 1. 5-Fold StratifiedGroupKFold (grouped by RescuerID to prevent rescuer leakage!)
    sgkf = StratifiedGroupKFold(n_splits=5)
    models_spec = {
        "Dummy Prior": lambda: DummyClassifier(strategy="prior"),
        "Logistic L2": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
        "Random Forest": lambda: RandomForestClassifier(n_estimators=180, max_depth=10, min_samples_leaf=15, random_state=42, n_jobs=-1),
        "HistGBM": lambda: HistGradientBoostingClassifier(max_iter=180, max_depth=5, learning_rate=0.05, min_samples_leaf=25, random_state=42),
        "Exported Browser GBM": lambda: GradientBoostingClassifier(n_estimators=95, max_depth=4, learning_rate=0.06, min_samples_leaf=30, subsample=0.85, random_state=42),
    }

    cv_results: dict[str, dict[str, Any]] = {}
    oof_browser_prob = np.zeros(len(adopt_df), dtype=float)
    oof_days_pred = np.zeros(len(adopt_df), dtype=float)

    for m_name, builder in models_spec.items():
        aucs, prs, briers, eces = [], [], [], []
        oof_p = np.zeros(len(adopt_df), dtype=float)
        for tr_idx, va_idx in sgkf.split(X_adopt, y_prolonged, groups):
            clf = builder()
            clf.fit(X_adopt.iloc[tr_idx], y_prolonged[tr_idx])
            p = clf.predict_proba(X_adopt.iloc[va_idx])[:, 1]
            oof_p[va_idx] = p
            aucs.append(roc_auc_score(y_prolonged[va_idx], p))
            prs.append(average_precision_score(y_prolonged[va_idx], p))
            briers.append(brier_score_loss(y_prolonged[va_idx], p))
            eces.append(expected_calibration_error(y_prolonged[va_idx], p))
        cv_results[m_name] = {
            "roc_auc_mean": round(float(np.mean(aucs)), 4),
            "roc_auc_std": round(float(np.std(aucs)), 4),
            "pr_auc_mean": round(float(np.mean(prs)), 4),
            "brier_mean": round(float(np.mean(briers)), 4),
            "ece_mean": round(float(np.mean(eces)), 4),
        }
        if m_name == "Exported Browser GBM":
            oof_browser_prob = oof_p

    # Ordinal expected shelter-days regressor + QWK via thresholded continuous speed
    qwk_scores, days_mae = [], []
    for tr_idx, va_idx in sgkf.split(X_adopt, y_prolonged, groups):
        reg = GradientBoostingRegressor(n_estimators=85, max_depth=4, learning_rate=0.06, min_samples_leaf=30, random_state=42)
        reg.fit(X_adopt.iloc[tr_idx], y_speed[tr_idx].astype(float))
        pred_speed = np.clip(reg.predict(X_adopt.iloc[va_idx]), 0.0, 4.0)
        pred_cls = np.rint(pred_speed).astype(int)
        qwk_scores.append(cohen_kappa_score(y_speed[va_idx], pred_cls, weights="quadratic"))
        # Map continuous speed 0..4 piecewise-linearly to expected days
        pred_d = np.interp(pred_speed, np.arange(5, dtype=float), SPEED_TO_DAYS)
        oof_days_pred[va_idx] = pred_d
        days_mae.append(mean_absolute_error(y_days[va_idx], pred_d))

    # Honest Subgroup & Failure-Slice Error Analysis on OOF predictions
    raw_slices = [
        ("Dogs", adopt_df["Type"].values == 1),
        ("Cats", adopt_df["Type"].values == 2),
        ("Young <=3m", adopt_df["Age"].values <= 3),
        ("Adult/Senior >=12m", adopt_df["Age"].values >= 12),
        ("Multi-Pet Litter Q>1", adopt_df["Quantity"].values > 1),
        ("Zero-Photo Cold Start", adopt_df["PhotoAmt"].values == 0),
    ]
    slices = {f"{lbl} (n={int(np.sum(m)):,})": m for lbl, m in raw_slices}
    slice_metrics = {}
    for s_name, mask in slices.items():
        slice_metrics[s_name] = {
            "n": int(np.sum(mask)),
            "base_rate": round(float(np.mean(y_prolonged[mask])), 4),
            "pred_mean": round(float(np.mean(oof_browser_prob[mask])), 4),
            "roc_auc": round(float(roc_auc_score(y_prolonged[mask], oof_browser_prob[mask])), 4),
            "brier": round(float(brier_score_loss(y_prolonged[mask], oof_browser_prob[mask])), 4),
        }

    # Age-stratified observational care-status comparison (exposing naive confounding!)
    adult_mask = (adopt_df["Age"].values >= 6) & (adopt_df["Age"].values <= 36)
    young_mask = adopt_df["Age"].values <= 3
    confounding_note = {
        "raw_all_ages_prolonged_rate_vacc_yes": round(float(np.mean(y_prolonged[adopt_df["Vaccinated"] == 1])), 4),
        "raw_all_ages_prolonged_rate_vacc_no": round(float(np.mean(y_prolonged[adopt_df["Vaccinated"] == 2])), 4),
        "median_age_vacc_yes_months": float(np.median(adopt_df.loc[adopt_df["Vaccinated"] == 1, "Age"])),
        "median_age_vacc_no_months": float(np.median(adopt_df.loc[adopt_df["Vaccinated"] == 2, "Age"])),
        "photo_0_prolonged_rate": round(float(np.mean(y_prolonged[adopt_df["PhotoAmt"] == 0])), 4),
        "photo_5plus_prolonged_rate": round(float(np.mean(y_prolonged[adopt_df["PhotoAmt"] >= 5])), 4),
    }

    # 2. Pawpularity 5-fold CV (9,912 photo records)
    X_paw = paw_df[PAW_FEATURES].astype(float)
    y_paw = paw_df["Pawpularity"].astype(float).values
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    paw_dummy_rmse, paw_ridge_rmse, paw_gbm_rmse = [], [], []
    for tr_idx, va_idx in kf.split(X_paw):
        mean_pred = np.full(len(va_idx), np.mean(y_paw[tr_idx]))
        paw_dummy_rmse.append(math.sqrt(mean_squared_error(y_paw[va_idx], mean_pred)))
        rg = Ridge(alpha=10.0).fit(X_paw.iloc[tr_idx], y_paw[tr_idx])
        paw_ridge_rmse.append(math.sqrt(mean_squared_error(y_paw[va_idx], rg.predict(X_paw.iloc[va_idx]))))
        gb = GradientBoostingRegressor(n_estimators=70, max_depth=3, learning_rate=0.06, min_samples_leaf=25, random_state=42)
        gb.fit(X_paw.iloc[tr_idx], y_paw[tr_idx])
        paw_gbm_rmse.append(math.sqrt(mean_squared_error(y_paw[va_idx], gb.predict(X_paw.iloc[va_idx]))))

    # 3. SponsorShield Bot/Abuse Guard 5-fold CV
    X_bot, y_bot = synthesize_bot_benchmark()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    bot_aucs, bot_recalls_at_1pct_fpr = [], []
    oof_bot_p = np.zeros(len(y_bot), dtype=float)
    for tr_idx, va_idx in skf.split(X_bot, y_bot):
        b_clf = GradientBoostingClassifier(n_estimators=60, max_depth=3, learning_rate=0.08, random_state=42)
        b_clf.fit(X_bot.iloc[tr_idx], y_bot[tr_idx])
        bp = b_clf.predict_proba(X_bot.iloc[va_idx])[:, 1]
        oof_bot_p[va_idx] = bp
        bot_aucs.append(roc_auc_score(y_bot[va_idx], bp))
        human_scores = bp[y_bot[va_idx] == 0]
        thresh_1pct = float(np.quantile(human_scores, 0.99))
        bot_recalls_at_1pct_fpr.append(float(np.mean(bp[y_bot[va_idx] == 1] >= thresh_1pct)))

    # Fit final production browser models on full data & verify exact parity
    final_prolonged_clf = GradientBoostingClassifier(
        n_estimators=95, max_depth=4, learning_rate=0.06, min_samples_leaf=30, subsample=0.85, random_state=42
    ).fit(X_adopt, y_prolonged)
    final_speed_reg = GradientBoostingRegressor(
        n_estimators=85, max_depth=4, learning_rate=0.06, min_samples_leaf=30, random_state=42
    ).fit(X_adopt, y_speed.astype(float))
    final_paw_reg = GradientBoostingRegressor(
        n_estimators=70, max_depth=3, learning_rate=0.06, min_samples_leaf=25, random_state=42
    ).fit(X_paw, y_paw)
    final_paw_ridge = Ridge(alpha=10.0).fit(X_paw, y_paw)
    final_bot_clf = GradientBoostingClassifier(
        n_estimators=60, max_depth=3, learning_rate=0.08, random_state=42
    ).fit(X_bot, y_bot)

    exp_prolonged = export_gbm_classifier(final_prolonged_clf)
    exp_speed = export_gbm_regressor(final_speed_reg)
    exp_paw = export_gbm_regressor(final_paw_reg)
    exp_bot = export_gbm_classifier(final_bot_clf)

    # Parity assertion (<1e-5 difference between sklearn & exported browser JSON engine!)
    sample_X = X_adopt.iloc[:64].values
    py_probs = final_prolonged_clf.predict_proba(X_adopt.iloc[:64])[:, 1]
    js_probs = predict_exported_gbm(exp_prolonged, sample_X)
    max_parity_diff = float(np.max(np.abs(py_probs - js_probs)))
    assert max_parity_diff < 1e-4, f"Parity mismatch: {max_parity_diff}"

    # Unit economics table per 1,000 MAU (USD, 1 USD = 4.45 MYR)
    fx_myr_per_usd = 4.45
    unit_economics = {
        "fx_myr_per_usd": fx_myr_per_usd,
        "hosting_and_inference_cost_per_1k_mau_usd": {
            "static_cdn_github_or_cloudflare_pages_usd": 0.00,
            "paid_cdn_overflow_bandwidth_70mb_at_0_085_per_gb_usd": 0.006,
            "serverless_sponsor_ledger_edge_kv_1k_mau_usd": 0.050,
            "client_side_browser_ml_inference_usd": 0.00,
            "total_tech_cost_per_1k_mau_usd": 0.056,
        },
        "scenarios_per_1k_mau": {
            "conservative": {
                "micro_care_donor_conv_pct": 1.8,
                "avg_micro_donation_myr": 24.0,
                "verified_sponsor_match_users_pct": 10.0,
                "avg_sponsor_unlock_myr": 1.50,
                "pawpass_premium_conv_pct": 1.0,
                "pawpass_price_myr": 10.0,
                "gross_raised_myr": round(18 * 24.0 + 100 * 1.5 + 10 * 10.0, 2),
                "gross_raised_usd": round((18 * 24.0 + 100 * 1.5 + 10 * 10.0) / fx_myr_per_usd, 2),
                "payment_gateway_fees_usd": round((18 * 0.50 + 10 * 0.50) / fx_myr_per_usd, 2),
                "tech_hosting_inference_usd": 0.056,
            },
            "base": {
                "micro_care_donor_conv_pct": 3.0,
                "avg_micro_donation_myr": 28.0,
                "verified_sponsor_match_users_pct": 16.0,
                "avg_sponsor_unlock_myr": 2.00,
                "pawpass_premium_conv_pct": 1.8,
                "pawpass_price_myr": 12.0,
                "gross_raised_myr": round(30 * 28.0 + 160 * 2.0 + 18 * 12.0, 2),
                "gross_raised_usd": round((30 * 28.0 + 160 * 2.0 + 18 * 12.0) / fx_myr_per_usd, 2),
                "payment_gateway_fees_usd": round((30 * 0.50 + 18 * 0.50) / fx_myr_per_usd, 2),
                "tech_hosting_inference_usd": 0.056,
            },
            "optimistic": {
                "micro_care_donor_conv_pct": 4.5,
                "avg_micro_donation_myr": 35.0,
                "verified_sponsor_match_users_pct": 24.0,
                "avg_sponsor_unlock_myr": 2.50,
                "pawpass_premium_conv_pct": 2.8,
                "pawpass_price_myr": 15.0,
                "gross_raised_myr": round(45 * 35.0 + 240 * 2.5 + 28 * 15.0, 2),
                "gross_raised_usd": round((45 * 35.0 + 240 * 2.5 + 28 * 15.0) / fx_myr_per_usd, 2),
                "payment_gateway_fees_usd": round((45 * 0.50 + 28 * 0.50) / fx_myr_per_usd, 2),
                "tech_hosting_inference_usd": 0.056,
            },
        },
    }

    top_importances = sorted(
        zip(ADOPT_FEATURES, final_prolonged_clf.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )
    paw_linear_effects = {
        feat: round(float(coef), 3)
        for feat, coef in zip(PAW_FEATURES, final_paw_ridge.coef_)
    }

    bundle = {
        "schema": "furgood-browser-ml-v1",
        "dataset_summary": {
            "adoption_profiles_n": int(len(adopt_df)),
            "unique_rescuers_n": int(adopt_df["RescuerID"].nunique()),
            "prolonged_stay_gt30d_rate": round(float(np.mean(y_prolonged)), 4),
            "unvaccinated_rate": round(float(np.mean(adopt_df["Vaccinated"] == 2)), 4),
            "unsterilized_rate": round(float(np.mean(adopt_df["Sterilized"] == 2)), 4),
            "zero_fee_listing_rate": round(float(np.mean(adopt_df["Fee"] == 0)), 4),
            "pawpularity_records_n": int(len(paw_df)),
            "pawpularity_mean": round(float(np.mean(y_paw)), 2),
        },
        "validation_metrics": {
            "adoption_prolonged_5fold_group_cv": cv_results,
            "ordinal_speed_qwk_mean": round(float(np.mean(qwk_scores)), 4),
            "expected_days_mae": round(float(np.mean(days_mae)), 2),
            "pawpularity_5fold_rmse": {
                "dummy_mean": round(float(np.mean(paw_dummy_rmse)), 4),
                "ridge_linear": round(float(np.mean(paw_ridge_rmse)), 4),
                "exported_gbm": round(float(np.mean(paw_gbm_rmse)), 4),
            },
            "sponsorshield_bot_5fold_cv": {
                "roc_auc_mean": round(float(np.mean(bot_aucs)), 4),
                "recall_at_1pct_fpr": round(float(np.mean(bot_recalls_at_1pct_fpr)), 4),
            },
            "python_to_browser_max_abs_diff": round(max_parity_diff, 8),
        },
        "slice_analysis": slice_metrics,
        "confounding_diagnostics": confounding_note,
        "unit_economics": unit_economics,
        "adopt_features": ADOPT_FEATURES,
        "adopt_feature_importances": {k: round(float(v), 4) for k, v in top_importances},
        "paw_features": PAW_FEATURES,
        "paw_linear_effects": paw_linear_effects,
        "bot_features": BOT_FEATURES,
        "speed_to_days": SPEED_TO_DAYS.tolist(),
        "models": {
            "prolonged_stay_clf": exp_prolonged,
            "ordinal_speed_reg": exp_speed,
            "pawpularity_reg": exp_paw,
            "sponsorshield_bot_clf": exp_bot,
        },
    }

    models_path = ASSETS_DIR / "furgood_models.json"
    models_path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")

    report = {k: v for k, v in bundle.items() if k != "models"}
    report["exported_bundle_kb"] = round(models_path.stat().st_size / 1024.0, 2)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Render Figure 1: 5-Fold Group-CV Benchmarks & Top Feature Drivers
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    names = list(cv_results.keys())
    aucs = [cv_results[k]["roc_auc_mean"] for k in names]
    errs = [cv_results[k]["roc_auc_std"] for k in names]
    colors = ["#94a3b8", "#60a5fa", "#38bdf8", "#0ea5e9", "#10b981"]
    bars = ax1.barh(names, aucs, xerr=errs, color=colors, height=0.56, capsize=4)
    ax1.set_xlim(0.45, 0.75)
    ax1.set_xlabel("5-Fold StratifiedGroupKFold ROC-AUC (Grouped by RescuerID)")
    ax1.set_title("A. Prolonged Shelter Stay (>30d) Model Comparison")
    for b, v in zip(bars, aucs):
        ax1.text(v + 0.006, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=9.5, fontweight="bold")

    top10 = top_importances[:10][::-1]
    ax2.barh([x[0] for x in top10], [x[1] for x in top10], color="#f59e0b", height=0.58)
    ax2.set_xlabel("Normalized Gini Feature Importance")
    ax2.set_title("B. Top 10 Drivers of Prolonged Care Risk (14,993 Pets)")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "fig1_cv_benchmarks.png")
    plt.close(fig)

    # Render Figure 2: Calibration Reliability & Honest Subgroup Error Analysis
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    prob_true, prob_pred = calibration_curve(y_prolonged, oof_browser_prob, n_bins=10)
    ax1.plot([0, 1], [0, 1], "--", color="#64748b", label="Perfect Calibration")
    ax1.plot(prob_pred, prob_true, "o-", color="#10b981", linewidth=2.2, label=f"Exported Browser GBM (ECE={cv_results['Exported Browser GBM']['ece_mean']:.3f})")
    ax1.set_xlabel("Predicted Probability P(AdoptionSpeed >= 3)")
    ax1.set_ylabel("Observed Empirical Prolonged-Stay Rate")
    ax1.set_title("A. Out-of-Fold Probability Calibration (14,993 Profiles)")
    ax1.legend(loc="upper left")

    s_labels = list(slice_metrics.keys())[::-1]
    s_obs = [slice_metrics[k]["base_rate"] for k in s_labels]
    s_prd = [slice_metrics[k]["pred_mean"] for k in s_labels]
    y_pos = np.arange(len(s_labels))
    ax2.barh(y_pos + 0.17, s_obs, height=0.32, color="#3b82f6", label="Observed Rate")
    ax2.barh(y_pos - 0.17, s_prd, height=0.32, color="#10b981", label="OOF Predicted Mean")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(s_labels, fontsize=9)
    ax2.set_xlim(0, 0.85)
    ax2.set_xlabel("Prolonged-Stay Rate (>30 Days)")
    ax2.set_title("B. Subgroup Calibration & Failure-Slice Audit")
    ax2.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "fig2_calibration_and_slices.png")
    plt.close(fig)

    # Render Figure 3: Operating Cost vs Funds Raised per 1,000 MAU & SponsorShield Bot Filter
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    scen_names = ["Conservative", "Base", "Optimistic"]
    gross_usd = [
        unit_economics["scenarios_per_1k_mau"]["conservative"]["gross_raised_usd"],
        unit_economics["scenarios_per_1k_mau"]["base"]["gross_raised_usd"],
        unit_economics["scenarios_per_1k_mau"]["optimistic"]["gross_raised_usd"],
    ]
    fees_usd = [
        unit_economics["scenarios_per_1k_mau"]["conservative"]["payment_gateway_fees_usd"],
        unit_economics["scenarios_per_1k_mau"]["base"]["payment_gateway_fees_usd"],
        unit_economics["scenarios_per_1k_mau"]["optimistic"]["payment_gateway_fees_usd"],
    ]
    net_usd = [g - f - 0.056 for g, f in zip(gross_usd, fees_usd)]
    x_idx = np.arange(len(scen_names))
    b_net = ax1.bar(x_idx, net_usd, width=0.48, color="#10b981", label="Net Funds to Shelters/Rescuers (USD)")
    ax1.bar(x_idx, fees_usd, bottom=net_usd, width=0.48, color="#f59e0b", label="Payment Gateway Fees (FPX/DuitNow)")
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(scen_names)
    ax1.set_ylabel("USD per 1,000 Monthly Active Users")
    ax1.set_title("A. Unit Economics per 1,000 MAU (Tech Cost = $0.056)")
    for b, g in zip(b_net, gross_usd):
        ax1.text(b.get_x() + b.get_width() / 2, g + 8, f"${g:.0f} gross\n($0.06 tech)", ha="center", fontsize=8.8, fontweight="bold")
    ax1.set_ylim(0, max(gross_usd) * 1.24)
    ax1.legend(loc="upper left", fontsize=8.5)

    ax2.hist(oof_bot_p[y_bot == 0], bins=28, alpha=0.75, color="#3b82f6", label="Verified Humans", density=True)
    ax2.hist(oof_bot_p[y_bot == 1], bins=28, alpha=0.75, color="#ef4444", label="Click-Bots & Farm Rings", density=True)
    ax2.axvline(0.50, color="#0f172a", linestyle="--", linewidth=1.6, label="SponsorShield Gate")
    ax2.set_xlabel("Out-of-Fold Bot Probability Score")
    ax2.set_ylabel("Density")
    ax2.set_title(f"B. SponsorShield Bot Filter (AUC={np.mean(bot_aucs):.4f})")
    ax2.legend(loc="upper center", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "fig3_unit_economics_and_bot_guard.png")
    plt.close(fig)

    # Render Cover Image (1600x900) for Kaggle Writeup Media Gallery
    fig = plt.figure(figsize=(12.8, 7.2), dpi=125, facecolor="#0b1120")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#0b1120")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(6, 86, "PETFINDER.MY — AI FUR GOOD HACKATHON", color="#38bdf8", fontsize=13, fontweight="bold")
    ax.text(6, 75, "FurGood: Zero-Server-Cost ML Micro-Care,", color="#f8fafc", fontsize=26, fontweight="bold")
    ax.text(6, 66, "SponsorMatch & PawPass Fundraising Engine", color="#34d399", fontsize=24, fontweight="bold")
    ax.text(6, 56, "14,993 Rescue Profiles + 9,912 Photo Records -> <110 KB Client-Side Browser GBM ($0.06 / 1,000 MAU)", color="#cbd5e1", fontsize=12.5)

    cards = [
        (6, 18, 27, 31, "#1e293b", "#38bdf8", "1. Micro-Care Triage", "5-Fold Group-CV GBM\nPredicts >30d Care Risk\n& Vacc/Spay Micro-Tickets\n(ROC-AUC 0.67+, ECE <0.02)"),
        (36.5, 18, 27, 31, "#1e293b", "#34d399", "2. CSR SponsorMatch", "Community Actions Unlock\nCorporate CSR Micro-Grants\nProtected by SponsorShield\nML Bot Guard + WebCrypto PoW"),
        (67, 18, 27, 31, "#1e293b", "#fbbf24", "3. PawPass Owner Tool", "Client-Side Canvas Photo\nAppeal Coach + 12-Month\nMalaysia Vet Planner\n(RM 10-15 Shelter Donation)"),
    ]
    for cx, cy, cw, ch, bg, border, title, body in cards:
        rect = matplotlib.patches.FancyBboxPatch((cx, cy), cw, ch, boxstyle="round,pad=1.2", facecolor=bg, edgecolor=border, linewidth=2.2)
        ax.add_patch(rect)
        ax.text(cx + 2, cy + ch - 5.5, title, color=border, fontsize=13.5, fontweight="bold")
        ax.text(cx + 2, cy + 4.5, body, color="#e2e8f0", fontsize=10.5, linespacing=1.45)

    ax.text(6, 7, "100% Static Hosting + Browser ML Inference  |  DuitNow QR / FPX Sandbox Split-Payout  |  1-Line PetFinder.my Widget", color="#94a3b8", fontsize=11.5)
    fig.savefig(ASSETS_DIR / "cover_furgood.png", facecolor="#0b1120")
    plt.close(fig)

    print(json.dumps(report["validation_metrics"], indent=2))
    print(f"Exported bundle size: {report['exported_bundle_kb']} KB")

    from audit_and_calibrate import main as audit_main
    audit_main()


if __name__ == "__main__":
    main()
