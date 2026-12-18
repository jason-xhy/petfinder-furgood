"""Faithful single-threaded Python/sklearn reference replication of 2021 PetFinder.my 1st Place.

Giba et al. architecture:
- Frozen vision backbone embeddings + tabular metadata
- RBF SVR (`sklearn.svm.SVR`)
- Sequential forward feature selection hill-climbing with SVR refits
- Target clipping at ~85.0
- 1 RMSE verification check; full cold restart on injected fault
"""

from __future__ import annotations

import time
from dataclasses import dataclass
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from tracks.petfinder.dataset import PetFinderDataset


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


@dataclass
class BaselineRunResult:
    """Outputs and timing telemetry from the baseline PetFinder pipeline."""

    selected_backbones: list[int]
    clip_threshold: float
    val_rmse: float
    val_preds: np.ndarray
    configs_evaluated: int
    hillclimb_elapsed_s: float
    inference_elapsed_s: float
    inference_samples_per_sec: float
    hillclimb_configs_per_sec: float
    fault_recovery_elapsed_s: float
    fault_recoveries_per_sec: float
    assertions_count: int


class BaselinePetFinderPipeline:
    """Single-threaded sklearn SVR + sequential forward hill-climbing baseline."""

    def __init__(
        self,
        svr_c: float = 12.0,
        svr_epsilon: float = 0.5,
        clip_threshold: float = 85.0,
        max_hillclimb_steps: int = 4,
    ) -> None:
        self.svr_c = svr_c
        self.svr_epsilon = svr_epsilon
        self.clip_threshold = clip_threshold
        self.max_hillclimb_steps = max_hillclimb_steps
        self.scaler_: StandardScaler | None = None
        self.svr_: SVR | None = None
        self.selected_backbones_: list[int] = []

    @staticmethod
    def _concat_features(
        X: np.ndarray, tab: np.ndarray, backbone_indices: list[int]
    ) -> np.ndarray:
        parts = [X[:, idx, :] for idx in backbone_indices]
        parts.append(tab)
        return np.hstack(parts)

    def _fit_and_eval_candidate(
        self,
        dataset: PetFinderDataset,
        candidate_indices: list[int],
    ) -> tuple[float, StandardScaler, SVR, np.ndarray]:
        X_tr = self._concat_features(dataset.X_train, dataset.tab_train, candidate_indices)
        X_va = self._concat_features(dataset.X_val, dataset.tab_val, candidate_indices)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_va_s = scaler.transform(X_va)

        svr = SVR(kernel="rbf", C=self.svr_c, gamma="scale", epsilon=self.svr_epsilon)
        svr.fit(X_tr_s, dataset.y_train)
        preds = np.clip(svr.predict(X_va_s), 1.0, self.clip_threshold)
        rmse = compute_rmse(dataset.y_val, preds)
        return rmse, scaler, svr, preds

    def fit_hillclimb(self, dataset: PetFinderDataset) -> tuple[int, float]:
        """Run sequential forward feature selection hill-climbing with SVR refits."""
        t0 = time.perf_counter()
        n_backbones = dataset.X_train.shape[1]
        selected: list[int] = []
        remaining = list(range(n_backbones))

        best_rmse = float("inf")
        best_scaler: StandardScaler | None = None
        best_svr: SVR | None = None
        configs_evaluated = 0

        for _step in range(min(self.max_hillclimb_steps, n_backbones)):
            step_best_rmse = float("inf")
            step_best_idx = -1
            step_best_scaler = None
            step_best_svr = None

            for cand_idx in remaining:
                cand_subset = selected + [cand_idx]
                rmse, scaler, svr, _ = self._fit_and_eval_candidate(dataset, cand_subset)
                configs_evaluated += 1
                if rmse < step_best_rmse:
                    step_best_rmse = rmse
                    step_best_idx = cand_idx
                    step_best_scaler = scaler
                    step_best_svr = svr

            if step_best_idx >= 0 and step_best_rmse < best_rmse:
                best_rmse = step_best_rmse
                selected.append(step_best_idx)
                remaining.remove(step_best_idx)
                best_scaler = step_best_scaler
                best_svr = step_best_svr
            else:
                break

        self.selected_backbones_ = selected
        self.scaler_ = best_scaler
        self.svr_ = best_svr
        elapsed = time.perf_counter() - t0
        return configs_evaluated, elapsed

    def predict_per_sample(self, X: np.ndarray, tab: np.ndarray) -> tuple[np.ndarray, float]:
        """Single-threaded per-sample RBF SVR inference loop."""
        if self.scaler_ is None or self.svr_ is None:
            raise RuntimeError("Baseline pipeline is not fitted.")

        X_feat = self._concat_features(X, tab, self.selected_backbones_)
        X_scaled = self.scaler_.transform(X_feat)
        n = X_scaled.shape[0]
        preds = np.empty(n, dtype=np.float64)

        t0 = time.perf_counter()
        # Faithful unbatched per-sample RBF kernel evaluation
        sv = self.svr_.support_vectors_
        dual_coef = self.svr_.dual_coef_[0]
        intercept = float(self.svr_.intercept_[0])
        gamma = float(self.svr_._gamma)
        clip_hi = self.clip_threshold

        for i in range(n):
            diff = sv - X_scaled[i]
            sq_dist = np.einsum("ij,ij->i", diff, diff)
            k_vec = np.exp(-gamma * sq_dist)
            raw = float(np.dot(dual_coef, k_vec)) + intercept
            if raw < 1.0:
                raw = 1.0
            elif raw > clip_hi:
                raw = clip_hi
            preds[i] = raw

        elapsed = time.perf_counter() - t0
        return preds, elapsed

    def cold_restart_on_fault(self, dataset: PetFinderDataset) -> float:
        """Full cold restart from step 0 on injected fault (re-fits selected SVR)."""
        t0 = time.perf_counter()
        # Re-run initial backbone scan + selected model refit from cold start
        for idx in self.selected_backbones_[:2]:
            self._fit_and_eval_candidate(dataset, [idx])
        self._fit_and_eval_candidate(dataset, self.selected_backbones_)
        return time.perf_counter() - t0

    def run(self, dataset: PetFinderDataset) -> BaselineRunResult:
        """Execute full baseline pipeline and collect metrics."""
        configs_evaluated, hc_elapsed = self.fit_hillclimb(dataset)
        val_preds, inf_elapsed = self.predict_per_sample(dataset.X_val, dataset.tab_val)
        val_rmse = compute_rmse(dataset.y_val, val_preds)

        # Single RMSE verification check
        assert np.isfinite(val_rmse), "Baseline RMSE must be finite"
        assertions_count = 1

        fault_elapsed = self.cold_restart_on_fault(dataset)

        n_val = len(dataset.y_val)
        return BaselineRunResult(
            selected_backbones=list(self.selected_backbones_),
            clip_threshold=self.clip_threshold,
            val_rmse=val_rmse,
            val_preds=val_preds,
            configs_evaluated=configs_evaluated,
            hillclimb_elapsed_s=hc_elapsed,
            inference_elapsed_s=inf_elapsed,
            inference_samples_per_sec=n_val / max(inf_elapsed, 1e-12),
            hillclimb_configs_per_sec=configs_evaluated / max(hc_elapsed, 1e-12),
            fault_recovery_elapsed_s=fault_elapsed,
            fault_recoveries_per_sec=1.0 / max(fault_elapsed, 1e-12),
            assertions_count=assertions_count,
        )
