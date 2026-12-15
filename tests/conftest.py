"""Shared fixtures and helpers for the Torch-free CHRONOS V2 runtime test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.biometrics.models import DEFAULT_MODELS_DIR, MODEL_REGISTRY  # noqa: E402


def all_production_models_present() -> bool:
    return all((DEFAULT_MODELS_DIR / spec.filename).is_file() for spec in MODEL_REGISTRY.values())


@pytest.fixture(scope="session")
def models_dir() -> Path:
    return DEFAULT_MODELS_DIR


@pytest.fixture
def synthetic_face_crop_224() -> np.ndarray:
    """Deterministic structured 224x224 uint8 BGR crop for numerical backend parity tests."""
    rng = np.random.default_rng(2026)
    y_grid, x_grid = np.mgrid[0:224, 0:224].astype(np.float32)
    cx, cy = 112.0, 112.0
    oval = ((x_grid - cx) / 72.0) ** 2 + ((y_grid - cy) / 92.0) ** 2
    skin_mask = np.clip(1.0 - oval, 0.0, 1.0)

    b = 95.0 + 70.0 * skin_mask + 12.0 * np.sin(x_grid * 0.06)
    g = 125.0 + 75.0 * skin_mask + 10.0 * np.cos(y_grid * 0.05)
    r = 155.0 + 65.0 * skin_mask + 8.0 * np.sin((x_grid + y_grid) * 0.04)
    img = np.stack([b, g, r], axis=-1)

    # Add synthetic eyes and mouth landmarks near canonical positions
    for ex, ey in ((77, 103), (147, 103)):
        dist2 = (x_grid - ex) ** 2 + (y_grid - ey) ** 2
        img[dist2 < 64.0] *= 0.25
    mouth = ((x_grid - 112.0) / 30.0) ** 2 + ((y_grid - 184.0) / 8.0) ** 2
    img[mouth < 1.0] = np.array([75.0, 80.0, 165.0], dtype=np.float32)

    noise = rng.normal(0.0, 2.5, size=img.shape).astype(np.float32)
    return np.clip(img + noise, 0.0, 255.0).astype(np.uint8)
