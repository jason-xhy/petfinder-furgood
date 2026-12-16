"""Automated verification suite for FurGood exported browser ML engine, edge cases, Rule 4b data security, and PII hygiene."""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUNDLE_PATH = ROOT / "docs" / "assets" / "furgood_models.json"
REPORT_PATH = ROOT / "ml" / "validation_report.json"


def eval_exported_gbm(model: dict, vec: list[float]) -> float:
    score = float(model["init_score"])
    lr = float(model["learning_rate"])
    for tr in model["trees"]:
        f, t, l, r, v = tr["f"], tr["t"], tr["l"], tr["r"], tr["v"]
        node = 0
        while f[node] >= 0:
            node = l[node] if vec[f[node]] <= t[node] else r[node]
        score += lr * v[node]
    if model["type"] == "gbm_binary_logistic":
        return 1.0 / (1.0 + math.exp(-score))
    return score


def test_bundle_schema_and_validation_metrics():
    assert BUNDLE_PATH.is_file()
    assert BUNDLE_PATH.stat().st_size < 250_000  # compact <250 KB client bundle
    bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    assert bundle["schema"] == "furgood-browser-ml-v1"
    assert len(bundle["adopt_features"]) == 33
    assert len(bundle["paw_features"]) == 12
    assert len(bundle["bot_features"]) == 8

    cv = bundle["validation_metrics"]["adoption_prolonged_5fold_group_cv"]
    assert cv["Exported Browser GBM"]["roc_auc_mean"] > cv["Dummy Prior"]["roc_auc_mean"] + 0.17
    assert cv["Exported Browser GBM"]["roc_auc_mean"] > cv["Logistic L2"]["roc_auc_mean"]
    assert bundle["validation_metrics"]["python_to_browser_max_abs_diff"] < 1e-4
    assert bundle["validation_metrics"]["sponsorshield_bot_5fold_cv"]["roc_auc_mean"] > 0.95


def test_browser_inference_edge_cases_and_monotonic_sanity():
    bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    clf = bundle["models"]["prolonged_stay_clf"]
    bot_clf = bundle["models"]["sponsorshield_bot_clf"]

    # Fast-adopt profile: purebred 2-month kitten with 6 photos, vaccinated, sterilized
    fast_kitten = [
        0, 2, math.log1p(2), 1, 0, 1, 0, 0, 1, 1, 3,
        1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 50, 0, 6, 1, 1, 1, 35, math.log1p(210), 0, 1, 1, 0,
    ]
    # High-risk profile: mixed 72-month senior dog, 0 photos, unsterilized, injured, empty description
    high_risk_dog = [
        1, 72, math.log1p(72), 0, 1, 0, 0, 1, 0, 3, 1,
        0, 1, 0, 1, 0, 1, 1, 4, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0.0, 0, 0, 0, 0,
    ]
    p_fast = eval_exported_gbm(clf, fast_kitten)
    p_slow = eval_exported_gbm(clf, high_risk_dog)
    assert 0.01 < p_fast < 0.40
    assert 0.60 < p_slow < 0.99
    assert p_slow > p_fast + 0.30

    # SponsorShield human vs fast click-bot burst
    human_vec = [2.4, 0.72, 3.5, 28.0, 95.0, 1.0, 1.0, 0.0]
    bot_vec = [32.0, 0.05, 0.3, 1.2, 40.0, 20.0, 0.33, 1.0]
    p_human = eval_exported_gbm(bot_clf, human_vec)
    p_bot = eval_exported_gbm(bot_clf, bot_vec)
    assert p_human < 0.20
    assert p_bot > 0.85


def test_no_raw_competition_data_no_live_scraping_and_no_pii():
    for ext in ("*.csv", "*.jpg", "*.jpeg"):
        leaked = list(ROOT.rglob(ext))
        assert leaked == [], f"Rule 4b violation — raw data file found: {leaked}"

    checked_files = [
        ROOT / "README.md",
        ROOT / "docs" / "index.html",
        ROOT / "docs" / "app.js",
        ROOT / "docs" / "styles.css",
        REPORT_PATH,
    ]
    for path in checked_files:
        text = path.read_text(encoding="utf-8")
        for forbidden in ("/Users/", "@gmail.com", "KGAT_"):
            assert forbidden not in text, f"Forbidden token {forbidden} in {path}"
        # Ensure app.js never fetches live petfinder.my endpoints
        if path.name == "app.js":
            assert "https://www.petfinder.my" not in text.lower()
            assert "http://www.petfinder.my" not in text.lower()
