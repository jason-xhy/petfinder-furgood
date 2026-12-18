"""Head-to-head reproducible benchmark: Baseline vs Factory Engine on PetFinder.my."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from tracks.petfinder.baseline import BaselinePetFinderPipeline
from tracks.petfinder.dataset import generate_petfinder_dataset
from tracks.petfinder.factory_engine import FactoryPetFinderEngine

RESULTS_PATH = Path(__file__).resolve().parent / "results.json"


def run_benchmark(write_results: bool = True) -> dict[str, Any]:
    """Run head-to-head PetFinder benchmark and optionally write results.json."""
    dataset = generate_petfinder_dataset(n_samples=3000, seed=2021)

    baseline = BaselinePetFinderPipeline(
        svr_c=12.0,
        svr_epsilon=0.5,
        clip_threshold=85.0,
        max_hillclimb_steps=3,
    )
    base_res = baseline.run(dataset)

    factory = FactoryPetFinderEngine(
        n_landmarks=128,
        ridge_alpha=4.0,
        clip_candidates=(83.0, 84.0, 85.0, 86.0, 87.0),
        max_hillclimb_steps=16,
        seed=2021,
    )
    fact_res = factory.run(dataset, baseline_rmse_ref=base_res.val_rmse)

    payload: dict[str, Any] = {
        "track": "petfinder",
        "dataset": {
            "n_train": int(len(dataset.y_train)),
            "n_val": int(len(dataset.y_val)),
            "n_backbones": int(dataset.X_train.shape[1]),
            "backbone_dim": int(dataset.X_train.shape[2]),
            "n_tabular": int(dataset.tab_train.shape[1]),
            "seed": int(dataset.seed),
        },
        "bounded_metrics": {
            "val_rmse": {
                "baseline": round(base_res.val_rmse, 6),
                "factory": round(fact_res.val_rmse, 6),
                "ratio": round(base_res.val_rmse / max(fact_res.val_rmse, 1e-12), 4),
                "unit": "rmse",
            }
        },
        "unbounded_metrics": {
            "batch_inference_throughput": {
                "baseline": round(base_res.inference_samples_per_sec, 2),
                "factory": round(fact_res.inference_samples_per_sec, 2),
                "ratio": round(
                    fact_res.inference_samples_per_sec
                    / max(base_res.inference_samples_per_sec, 1e-12),
                    2,
                ),
                "unit": "samples/sec",
            },
            "hillclimb_eval_rate": {
                "baseline": round(base_res.hillclimb_configs_per_sec, 2),
                "factory": round(fact_res.hillclimb_configs_per_sec, 2),
                "ratio": round(
                    fact_res.hillclimb_configs_per_sec
                    / max(base_res.hillclimb_configs_per_sec, 1e-12),
                    2,
                ),
                "unit": "configs/sec",
            },
            "l4_fault_recovery_rate": {
                "baseline": round(base_res.fault_recoveries_per_sec, 4),
                "factory": round(fact_res.fault_recoveries_per_sec, 2),
                "ratio": round(
                    fact_res.fault_recoveries_per_sec
                    / max(base_res.fault_recoveries_per_sec, 1e-12),
                    2,
                ),
                "unit": "recoveries/sec",
            },
            "verification_assertions_per_run": {
                "baseline": float(base_res.assertions_count),
                "factory": float(fact_res.assertions_count),
                "ratio": round(
                    fact_res.assertions_count / max(float(base_res.assertions_count), 1.0),
                    2,
                ),
                "unit": "assertions/run",
            },
        },
        "governance": asdict(fact_res.governance),
    }

    if write_results:
        RESULTS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return payload


def main() -> None:
    payload = run_benchmark(write_results=True)
    rmse = payload["bounded_metrics"]["val_rmse"]
    print(
        f"[petfinder] RMSE: baseline={rmse['baseline']:.4f}, "
        f"factory={rmse['factory']:.4f} (parity_ratio={rmse['ratio']:.4f}x)"
    )
    for name, m in payload["unbounded_metrics"].items():
        print(
            f"[petfinder] {name}: baseline={m['baseline']} {m['unit']}, "
            f"factory={m['factory']} {m['unit']} -> {m['ratio']:.2f}x"
        )


if __name__ == "__main__":
    main()
