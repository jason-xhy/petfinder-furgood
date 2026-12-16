# FurGood — Zero-Server-Cost ML Digital Fundraising Engine for PetFinder.my

- **Competition**: [Kaggle — PetFinder.my: AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good) (`$50,000` Research Hackathon)
- **Live Interactive Demo**: https://jason-xhy.github.io/petfinder-furgood/
- **2-Minute Walkthrough Video**: https://youtu.be/o4rY4RArgjk
- **Compact PetFinder.my Listing Widget**: https://jason-xhy.github.io/petfinder-furgood/?mode=widget&pet=kopi
- **Reproducible Public Kaggle Notebook**: https://www.kaggle.com/code/jason5xie/furgood-ml-fundraising-engine-validation
- **License**: Apache-2.0 (Software & ML Code) · CC BY 4.0 (Documentation & Figures)

---

## Problem & Architecture

In `petfinder-adoption-prediction` (`14,993` rescue listings across `5,595` Malaysian rescuers), **49.7%** of dogs and cats stay in shelter or foster care beyond 30 days (`28.0%` exceed 100 days), while **84.5%** list `Fee = RM 0`. Generic *"Donate Now"* buttons fail to convert casual visitors, while server-hosted LLM wrappers cost more in monthly API/GPU bills than small shelters raise.

**FurGood** compiles a validated suite of classical gradient-boosted decision trees into a **`158.5 KB` static browser bundle (`docs/assets/furgood_models.json`)** executing in **`<2 ms` client-side** at **$0.00 inference cost** (`$0.056 / 1,000 MAU` total hosting + serverless ledger cost), powering three synergistic revenue loops:

1. **Micro-Care Rescue Triage (`prolonged_stay_clf` + `ordinal_speed_reg`)**: Predicts prolonged-care probability $P(\text{AdoptionSpeed} \ge 3)$ and expected shelter duration, converting abstract donations into concrete, medical-gap-prioritized tickets (*RM 12 3-Day Food*, *RM 25 Deworming*, *RM 55 Core Vaccine*, *RM 80 Spay/Neuter Share*) with simulated **DuitNow Nonprofit QR (0% fee)**, **FPX (RM 0.50)**, and **Stripe Connect** split-settlement receipts.
2. **Corporate CSR `SponsorMatch` + `SponsorShield` Bot Guard (`sponsorshield_bot_clf`)**: Everyday non-paying pet lovers unlock RM 2.00 corporate CSR micro-grants for high-urgency pets via a 20-second pet-welfare check, protected by an 8-feature session anomaly GBM (`ROC-AUC 0.9922`, `91.8%` recall @ 1% FPR), **WebCrypto SHA-256 Proof-of-Work**, and hard daily pool caps.
3. **`PawPass` Pet-Owner Photo Appeal Coach & 12-Month Vet Planner**: Pet owners unlock an on-device HTML5 Canvas pixel computer-vision grader (2D Laplacian sharpness, luminance exposure, subject framing + `Pawpularity` GBM) and personalized Malaysian preventive vet calendar via a voluntary **RM 12** shelter contribution.

---

## Key Empirical Validation Results (5-Fold `StratifiedGroupKFold` by `RescuerID`)

| Model | ROC-AUC (mean ± std) | PR-AUC | Brier | ECE |
|---|---:|---:|---:|---:|
| Dummy Prior | `0.5000 ± 0.0000` | `0.4973` | `0.2500` | `0.0002` |
| Logistic Regression (L2) | `0.6696 ± 0.0193` | `0.6626` | `0.2282` | `0.0206` |
| Random Forest | `0.6829 ± 0.0182` | `0.6725` | `0.2253` | `0.0249` |
| HistGradientBoosting | `0.6844 ± 0.0196` | `0.6761` | `0.2241` | `0.0232` |
| **Exported Browser GBM (`158.5 KB`)** | **`0.6902 ± 0.0199`** | **`0.6829`** | **`0.2225`** | **`0.0223`** |

### Honest Error & Confounding Findings
- **Age Confounding in Raw Care Flags**: Unstratified listings show higher prolonged-stay rates for `Vaccinated=Yes` (`56.2%`) than `Vaccinated=No` (`43.3%`) because unvaccinated animals have a median age of **2 months** (fast-adopted puppies/kittens) vs **7 months** for vaccinated adults. FurGood prioritizes care tickets from verified unmet medical flags + predicted care days rather than naive observational causal claims.
- **Zero-Photo Cold Start**: `0`-photo profiles suffer a **72.4%** prolonged-stay rate vs **48.4%** for `5+` photos (`-24.0 pp`), driving our automated rescuer media coaching.
- **Pawpularity 12-Flag Null Finding**: On `9,912` Pawpularity records, binary metadata flags alone yield `RMSE = 20.5893` vs `Dummy = 20.5897`, motivating real client-side Canvas Laplacian sharpness & exposure diagnostics.

---

## Monthly Unit Economics (per 1,000 MAU)

| Scenario | Gross Raised | Gateway Fees | Tech Hosting + Inference | Net to Shelters |
|---|---:|---:|---:|---:|
| **Conservative** | `$153.26` (`RM 682`) | `$3.15` | **`$0.056`** | **`$150.05`** |
| **Base** | `$309.21` (`RM 1,376`) | `$5.39` | **`$0.056`** | **`$303.76`** |
| **Optimistic** | `$583.15` (`RM 2,595`) | `$8.20` | **`$0.056`** | **`$574.89`** |

---

## Data Security & Anti-Scraping Compliance

- **Zero Raw Competition Data Redistributed**: In strict compliance with Competition Rule 4b, raw Kaggle CSVs/images are never stored in this repository (`PETFINDER_RAW_DIR` is external; live demo uses synthetic shelter profiles).
- **Zero Live PetFinder.my Scraping**: No requests are ever sent to `petfinder.my` production servers.

## Reproduce Locally

```bash
PETFINDER_RAW_DIR=/path/to/kaggle_csvs uv run --with pandas --with numpy --with scikit-learn --with matplotlib python3 ml/train_and_export.py
uv run --with pytest --with numpy pytest -v tests/test_furgood.py
```
