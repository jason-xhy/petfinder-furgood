"""Deterministic synthetic multi-backbone embedding dataset for PetFinder.my Pawpularity."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

BACKBONE_NAMES: tuple[str, ...] = (
    "swin_large_384",
    "beit_large_384",
    "eva_large_336",
    "convnext_large",
    "vit_large_384",
    "nfnet_f3",
    "effnet_b7",
    "resnext101_32x8d",
)

TABULAR_FEATURES: tuple[str, ...] = (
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
)


@dataclass(frozen=True)
class PetFinderDataset:
    """Deterministic multi-backbone vision + tabular dataset for Pawpularity."""

    X_train: np.ndarray  # (n_train, n_backbones, backbone_dim)
    X_val: np.ndarray  # (n_val, n_backbones, backbone_dim)
    tab_train: np.ndarray  # (n_train, n_tabular)
    tab_val: np.ndarray  # (n_val, n_tabular)
    y_train: np.ndarray  # (n_train,)
    y_val: np.ndarray  # (n_val,)
    backbone_names: tuple[str, ...]
    tabular_names: tuple[str, ...]
    seed: int


def generate_petfinder_dataset(
    n_samples: int = 3200,
    n_backbones: int = 8,
    backbone_dim: int = 32,
    n_tabular: int = 12,
    val_fraction: float = 0.25,
    seed: int = 2021,
) -> PetFinderDataset:
    """Generate deterministic multi-backbone embeddings and Pawpularity targets in [1, 100].

    Includes a realistic right-tail (>85) where target clipping improves generalization.
    """
    if n_backbones != len(BACKBONE_NAMES):
        raise ValueError(f"Expected {len(BACKBONE_NAMES)} backbones, got {n_backbones}")
    if n_tabular != len(TABULAR_FEATURES):
        raise ValueError(f"Expected {len(TABULAR_FEATURES)} tabular features, got {n_tabular}")

    rng = np.random.default_rng(seed)

    # Latent visual factors (e.g. cuteness, lighting, framing, sharpness, pose, background)
    n_latent = 6
    Z = rng.normal(0.0, 1.0, size=(n_samples, n_latent))

    # Binary tabular metadata correlated with latent factors
    tab_logits = Z @ rng.normal(0.0, 0.5, size=(n_latent, n_tabular)) - 0.6
    tab_probs = 1.0 / (1.0 + np.exp(-tab_logits))
    tab = (rng.uniform(0.0, 1.0, size=(n_samples, n_tabular)) < tab_probs).astype(np.float64)

    # Backbone-specific projections with varying SNR (mirroring Swin/BEiT > ResNeXt)
    snr_scales = np.array([1.00, 0.95, 0.92, 0.88, 0.85, 0.78, 0.72, 0.65], dtype=np.float64)
    noise_scales = np.array([0.22, 0.24, 0.26, 0.28, 0.30, 0.34, 0.38, 0.42], dtype=np.float64)

    X = np.empty((n_samples, n_backbones, backbone_dim), dtype=np.float64)
    for b in range(n_backbones):
        W_b = rng.normal(0.0, 1.0 / np.sqrt(n_latent), size=(n_latent, backbone_dim))
        # Mild nonlinear embedding distortion per backbone
        raw_b = snr_scales[b] * (Z @ W_b + 0.15 * np.tanh(Z @ W_b))
        raw_b += rng.normal(0.0, noise_scales[b], size=(n_samples, backbone_dim))
        # L2-normalize per sample (typical for frozen vision backbone embeddings)
        norms = np.linalg.norm(raw_b, axis=1, keepdims=True) + 1e-8
        X[:, b, :] = raw_b / norms

    # Realistic nonlinear Pawpularity target in [1, 100] with right tail > 85
    w_lat = np.array([7.5, -5.2, 4.8, 3.6, -2.9, 2.4], dtype=np.float64)
    w_tab = rng.normal(0.0, 1.4, size=(n_tabular,))
    radial = 6.0 * np.exp(-0.15 * np.sum(Z[:, :3] ** 2, axis=1))
    interaction = 2.8 * np.sin(Z[:, 0] * 0.9) * np.cos(Z[:, 1] * 0.8)
    base_score = 38.0 + Z @ w_lat + radial + interaction + tab @ w_tab

    # Right-skewed tail noise so ~10% of samples exceed 85
    tail_boost = rng.exponential(scale=12.0, size=n_samples) * (
        rng.uniform(0.0, 1.0, size=n_samples) < 0.25
    )
    eps = rng.normal(0.0, 4.5, size=n_samples)
    y = np.clip(base_score + tail_boost + eps, 1.0, 100.0)

    n_val = int(round(n_samples * val_fraction))
    n_train = n_samples - n_val

    return PetFinderDataset(
        X_train=X[:n_train],
        X_val=X[n_train:],
        tab_train=tab[:n_train],
        tab_val=tab[n_train:],
        y_train=y[:n_train],
        y_val=y[n_train:],
        backbone_names=BACKBONE_NAMES,
        tabular_names=TABULAR_FEATURES,
        seed=seed,
    )
