"""Automated verification suite for FurGood exported browser ML engine, calibration, explainability, fairness, bot guard, HTML/JS integrity, and Rule 4b data security."""
from __future__ import annotations

import json
import math
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUNDLE_PATH = ROOT / "docs" / "assets" / "furgood_models.json"
REPORT_PATH = ROOT / "ml" / "validation_report.json"
HTML_PATH = ROOT / "docs" / "index.html"
JS_PATH = ROOT / "docs" / "app.js"
CSS_PATH = ROOT / "docs" / "styles.css"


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
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, score))))
    return score


def apply_platt(cal: dict, raw_prob: float) -> float:
    p = min(1.0 - 1e-6, max(1e-6, raw_prob))
    logit = math.log(p / (1.0 - p))
    z = cal["platt_coef"] * logit + cal["platt_intercept"]
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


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
        HTML_PATH,
        JS_PATH,
        CSS_PATH,
        REPORT_PATH,
    ]
    for path in checked_files:
        text = path.read_text(encoding="utf-8")
        for forbidden in ("/Users/", "@gmail.com", "KGAT_"):
            assert forbidden not in text, f"Forbidden token {forbidden} in {path}"
        if path.name == "app.js":
            assert "https://www.petfinder.my" not in text.lower()
            assert "http://www.petfinder.my" not in text.lower()


def test_calibration_metadata_and_bounds():
    bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    cal = bundle["calibration"]
    assert 0.5 < cal["platt_coef"] < 2.0
    assert 0.5 <= cal["temperature"] <= 2.0
    assert 0.10 < cal["raw_brier"] < 0.25
    assert 0.10 < cal["platt_brier"] < 0.25
    assert 0.0 <= cal["raw_ece"] < 0.05
    assert 0.0 <= cal["platt_ece"] < 0.05
    assert len(cal["reliability_bins"]) >= 5


def test_platt_calibration_monotonicity_and_range():
    bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    cal = bundle["calibration"]
    probs = [0.1, 0.25, 0.5, 0.75, 0.9]
    cals = [apply_platt(cal, p) for p in probs]
    assert all(0.0 < c < 1.0 for c in cals)
    assert cals == sorted(cals)


def test_ensemble_metadata_weights_sum_to_one():
    bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    ens = bundle["ensemble_metadata"]
    weights = ens["inverse_brier_weights"]
    assert len(weights) >= 4
    assert abs(sum(weights.values()) - 1.0) < 0.01
    assert ens["exported_browser_model"] in ens["candidate_models"]


def test_explainability_schema_and_preset_drivers():
    bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    exp = bundle["explainability"]
    assert len(exp["baseline_vector"]) == 33
    assert len(exp["groups"]) >= 10
    presets = exp["preset_explanations"]
    for pid in ("kopi", "mochi", "raja", "bintang", "nala", "cendol"):
        assert pid in presets
        drivers = presets[pid]
        assert len(drivers) == 3
        for d in drivers:
            assert d["direction"] in ("increases_risk", "reduces_risk")
            assert isinstance(d["delta_prob"], float)
            assert abs(d["delta_prob"]) > 0.0


def test_live_counterfactual_explainability_zero_photo_penalty():
    bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    clf = bundle["models"]["prolonged_stay_clf"]
    base_vec = list(bundle["explainability"]["baseline_vector"])
    no_photo_vec = list(base_vec)
    no_photo_vec[23] = 0.0  # photo_amt = 0
    assert eval_exported_gbm(clf, no_photo_vec) > eval_exported_gbm(clf, base_vec)


def test_ordinal_speed_regressor_and_days_interpolation():
    bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    reg = bundle["models"]["ordinal_speed_reg"]
    speed_to_days = bundle["speed_to_days"]

    fast_kitten = [
        0, 2, math.log1p(2), 1, 0, 1, 0, 0, 1, 1, 3,
        1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 50, 0, 6, 1, 1, 1, 35, math.log1p(210), 0, 1, 1, 0,
    ]
    senior_dog = [
        1, 72, math.log1p(72), 0, 1, 0, 0, 1, 0, 3, 1,
        0, 1, 0, 1, 0, 1, 1, 4, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0.0, 0, 0, 0, 0,
    ]
    s_fast = max(0.0, min(4.0, eval_exported_gbm(reg, fast_kitten)))
    s_slow = max(0.0, min(4.0, eval_exported_gbm(reg, senior_dog)))
    assert s_slow > s_fast + 0.5
    d_fast = speed_to_days[int(s_fast)]
    d_slow = speed_to_days[min(4, int(round(s_slow)))]
    assert d_slow > d_fast


def test_pawpularity_regressor_blur_vs_sharp_sanity():
    bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    paw_reg = bundle["models"]["pawpularity_reg"]
    sharp_vec = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    blurry_vec = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1]
    assert eval_exported_gbm(paw_reg, sharp_vec) > eval_exported_gbm(paw_reg, blurry_vec)


def test_fairness_and_slice_audit_in_report():
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    audit = report["fairness_and_slice_audit"]
    dims = audit["dimensions"]
    for dim in ("species", "age_bucket", "photo_count", "state"):
        assert dim in dims and len(dims[dim]) >= 2
        for slice_stats in dims[dim].values():
            assert slice_stats["roc_auc"] > 0.55
            assert slice_stats["brier"] < 0.30
    assert audit["summary"]["audit_passed"] is True


def test_adversarial_bot_guard_stress_tests_in_report():
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    stress = report["adversarial_bot_guard_stress_tests"]
    assert stress["overall_stress_roc_auc"] > 0.95
    scens = stress["scenarios"]
    assert scens["fast_click_farm"]["detection_rate"] > 0.95
    assert scens["stealth_sybil_ring"]["detection_rate"] > 0.70
    assert scens["mimicry_dwell_spoof"]["detection_rate"] > 0.70
    assert scens["genuine_mobile_human"]["false_positive_rate"] < 0.05


def test_bot_guard_live_inference_adversarial_vectors():
    bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    bot_clf = bundle["models"]["sponsorshield_bot_clf"]
    # [actions_per_min, inter_event_cv, pointer_entropy, dwell_seconds, pow_solve_ms, ip_subnet_burst, quiz_accuracy, headless_flag]
    mimicry_bot = [11.2, 0.14, 0.92, 28.5, 110.0, 7.0, 1.0, 1.0]
    stealth_ring = [9.8, 0.19, 1.15, 4.2, 140.0, 8.0, 0.67, 1.0]
    mobile_human = [2.6, 0.71, 3.55, 25.0, 120.0, 1.0, 1.0, 0.0]
    assert eval_exported_gbm(bot_clf, mimicry_bot) >= 0.45
    assert eval_exported_gbm(bot_clf, stealth_ring) >= 0.45
    assert eval_exported_gbm(bot_clf, mobile_human) < 0.20


def test_html_js_dom_id_integrity():
    html = HTML_PATH.read_text(encoding="utf-8")
    js = JS_PATH.read_text(encoding="utf-8")
    html_ids = set(re.findall(r'id="([^"]+)"', html))
    js_ids = set(re.findall(r'getElementById\("([^"]+)"\)', js))
    missing = js_ids - html_ids
    assert not missing, f"JS references missing HTML IDs: {missing}"


def test_html_assets_and_widget_mode_integrity():
    html = HTML_PATH.read_text(encoding="utf-8")
    for required_id in ("explainBadges", "calNoteTag", "csrPoolBudget", "csrFundedMatches", "btnSimMimicry"):
        assert f'id="{required_id}"' in html
    for asset in ("fig1_cv_benchmarks.png", "fig2_calibration_and_slices.png", "fig3_unit_economics_and_bot_guard.png", "furgood_models.json"):
        assert (ROOT / "docs" / "assets" / asset).is_file()


def test_unit_economics_tech_cost_bounds():
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    ue = report["unit_economics"]
    assert ue["hosting_and_inference_cost_per_1k_mau_usd"]["total_tech_cost_per_1k_mau_usd"] < 0.10
    for scen in ue["scenarios_per_1k_mau"].values():
        assert scen["gross_raised_usd"] > scen["payment_gateway_fees_usd"] + scen["tech_hosting_inference_usd"]
