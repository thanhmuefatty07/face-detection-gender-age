# CHRONOS-HybridNet V2 Flagship + SCRFD-10G (Torch-Free Runtime)

Ultra-clean, **100% Torch-free** face detection, exact `REF_224` 5-point similarity alignment, calibrated **Conformal-90 age-range** estimation, gender classification, and 128-D Re-ID multi-face tracking powered by:

- **Face Detector**: InsightFace **`SCRFD-10G`** (`models/scrfd_10g.onnx`, `4.23M` params, `82.80%` WIDERFace Hard AP) running natively on **ONNX Runtime** or **OpenVINO CPU (`f32`)** with fixed `640×640` aspect-preserving letterboxing, shape-keyed 9-head decoding, vectorized NumPy NMS, and strict fail-closed `[]` behavior (zero `insightface` dependency, zero ghost detections).
- **Biometric Estimator**: **`CHRONOS-HybridNet V2 Flagship (p4)`** (`models/chronos_v2_flagship.onnx`, `96.71M` params, opset-17, baked `chronological` provenance + Stage-3 calibration `T_age=0.91598`, `T_gender=1.05945`, `gender_bias=+0.25`) paired with **Tight `<=5y` (`[P25, P75]` IQR, hard-capped at `5` years)** CDF intervals clamped inside **1D `pred_age`-band Mondrian Conformal-90** (`std_floor=0.25`, zero std inflation).
- **Range-Only Calibrated HUD**: Visual overlays display calibrated age ranges only (default `Tight <=5y`, e.g. `25-30y | Female 99%`, switchable live via `[A]` to `Bracket 23` or `Conformal 90%`) stabilized with `ByteTracker` (Tier-2 IoU + 128-D Re-ID) + `OneEuroLandmarkFilter` + dual Age/Sex anti-jitter `TargetLocker`, while `--json` exposes full structured fields (`age_range_tight`, `age_range_90`, `age_bracket_23`, `age_display_mode`, `gender`, `gender_confidence`, `age_expected`).

```mermaid
flowchart LR
    IN["Webcam / Image / Video"] --> DET["SCRFD-10G (640x640 Letterbox)\nCoreML / OpenVINO f32 / ORT | Fail-Closed"]
    DET --> ALN["Exact REF_224 Aligner\nUnweighted Umeyama 5-pt\nINTER_LANCZOS4 | RGB [-1,1]"]
    ALN --> EST["Flagship V2 ONNX (96.71M)\nOpenVINO CPU f32 (x86) / ORT CPU 6T (M-series)\nOptional Flip-TTA | Baked Cal + 128-D Re-ID"]
    EST --> TRK["ByteTracker (Tier-2 IoU + 128-D Re-ID)\n+ OneEuroLandmarkFilter\n+ Tight <=5y / Conformal-90 + TargetLocker"]
    TRK --> OUT["Range-Only HUD & CLI JSON\n25-30y | Female 99%"]
```

---

## Project Structure

```text
face-detection-gender-age/
├── README.md
├── pyproject.toml                    # Ruff (E/F/W/I/B) & pytest configuration
├── requirements.txt                  # Minimal Torch-free deps: onnxruntime, openvino, opencv-python, numpy
├── fetch_models.py                   # SHA-256-verified downloader (GitHub Releases v2.0.0-models, zero auth)
├── run_client.py                     # Real-time webcam / video range-only HUD (auto-mirror, [A]/[M]/[R])
├── run.bat / run.sh / run.command    # Hardened launchers (PEP 668 auto-.venv + SHA-256 verification)
├── .github/workflows/ci.yml          # SHA-pinned CI (Lint + Ubuntu/Windows/macOS test matrix)
├── models/                           # Gitignored binaries (fetched & SHA-256 verified locally)
│   ├── scrfd_10g.onnx
│   ├── chronos_v2_flagship.onnx
│   └── chronos_v2_flagship_calibration.json
├── src/biometrics/
│   ├── __init__.py                   # Public API
│   ├── cli.py                        # Image / folder / video CLI (`--json`, `--output`, `--age-mode`)
│   ├── models.py                     # Pinned SHA-256 registry & fail-closed path/ancestor-link/hash validator
│   ├── types.py                      # Dataclasses: BoundingBox, FaceDetection, BiometricEstimate, TrackedFace
│   ├── geometry.py                   # Exact unweighted Umeyama -> ARCFACE_CANONICAL_224, head pose, One-Euro
│   ├── scrfd.py                      # Native SCRFD-10G (640x640 letterbox, shape-keyed decoder, vectorized NMS)
│   ├── conformal.py                  # Tight <=5y [P25,P75] IQR + 1D pred_age Mondrian Conformal-90 + 23 brackets
│   ├── estimator.py                  # Torch-free Flagship V2 engine (OpenVINO CPU f32 & ORT CPU + Flip-TTA)
│   ├── tracker.py                    # Pure-NumPy ByteTracker (Tier-2 + 128-D Re-ID) + anti-jitter TargetLocker
│   └── pipeline.py                   # Unified synchronous & async pipeline + range-only HUD renderer
└── tests/
    ├── conftest.py
    ├── test_scrfd_and_alignment.py
    ├── test_estimator_and_conformal.py
    ├── test_tracker_and_pipeline.py
    └── test_security_hardening.py
```

> **Training, Dataset & Verification Archive**: All dataset curation, mining, Stage-1/2/3/4 training/verification scripts, notebooks, reports, configs, and legacy PyTorch modules (`470` files) are archived privately on Kaggle at `vnthanhphm/chronos-v2-dataset-pipeline-archive` (with full `ARCHIVE_SHA256SUMS.txt` and `archive_manifest.json`).

---

## Quick Start

### 1. Install Minimal Torch-Free Dependencies

```bash
pip install -r requirements.txt
```

### 2. Fetch & SHA-256-Verify Production Models

All 3 pinned production models are hosted directly on **GitHub Releases (`v2.0.0-models`)** — no Kaggle CLI or authentication required:

```bash
python fetch_models.py
```

Verify existing local artifacts offline at any time (exit code `0` iff all 3 SHA-256 digests match bit-for-bit):

```bash
python fetch_models.py --verify-only
```

| Artifact (`models/`) | Exact Size | Pinned SHA-256 | Source |
| :--- | ---: | :--- | :--- |
| `scrfd_10g.onnx` | `16,923,827 B` | `5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91` | GitHub Releases `v2.0.0-models` (`scrfd_10g.onnx`) |
| `chronos_v2_flagship.onnx` | `387,283,300 B` | `9bb369770fd4a8ce8f1e1ef9e03cfccad4fa740351c56b13f225c46fa020066f` | GitHub Releases `v2.0.0-models` (`chronos_v2_flagship.onnx`) |
| `chronos_v2_flagship_calibration.json` | `38,134 B` | `cb0c9214ee05c7596f621a66f00ae664f94eef0ea866052d69d76890b057742e` | GitHub Releases `v2.0.0-models` (`chronos_v2_flagship_calibration.json`) |

*(Optional backup mirror: Flagship V2 weights are also archived privately on Kaggle at `vnthanhphm/chronos-v2-flagship-final`; pass `--kaggle-config-dir <dir>` to fetch from Kaggle.)*

---

## Usage

### Single Image / Folder / Video CLI

```bash
# Range-only summary on a single image (default age mode: tight <=5y [P25, P75] IQR)
python -m src.biometrics.cli path/to/portrait.jpg

# Switch age range display mode (`tight`, `bracket`, or `conformal90`)
python -m src.biometrics.cli path/to/portrait.jpg --age-mode conformal90

# Structured JSON output (exposes age_range_tight, age_range_90, age_bracket_23, gender, gender_confidence, age_expected)
python -m src.biometrics.cli path/to/portrait.jpg --json

# Save range-only annotated image or video, optionally with Flip-TTA
python -m src.biometrics.cli path/to/portrait.jpg --output annotated.jpg --flip-tta
python -m src.biometrics.cli path/to/folder/ --json --backend onnxruntime
python -m src.biometrics.cli path/to/clip.mp4 --output annotated.mp4
```

### Real-Time Webcam / Video HUD

```bash
# Direct Python launch (auto-mirrors live webcams, Tight <=5y age range by default)
python run_client.py --source 0 --show-fps

# Customize age mode, mirror override, runtime backend, or Flip-TTA
python run_client.py --source 0 --age-mode tight --no-mirror --show-fps
python run_client.py --source path/to/video.mp4 --age-mode conformal90 --flip-tta --show-fps

# Network streams require explicit opt-in (`--allow-network-source`)
python run_client.py --source rtsp://camera.local/stream --allow-network-source --show-fps

# Or use the hardened OS launchers (auto-.venv on macOS/Linux PEP 668 + SHA-256 verification)
run.bat          # Windows
./run.sh         # Linux / macOS
./run.command    # macOS Finder double-click / terminal
```

HUD controls:
- **`[A]`**: Cycle age display mode live (`Tight <=5y` -> `Bracket 23` -> `Conformal 90%`) without resetting locks
- **`[M]`**: Toggle horizontal webcam mirror (resets tracker cleanly)
- **`[R]`**: Reset tracker & `TargetLocker` state
- **`[Q]` / `[ESC]`**: Quit

---

## Measured Benchmarks

### Apple Silicon (macOS ARM64 — Apple M1 Pro)

Measured with `--backend auto` (`SCRFD-10G` on `CoreMLExecutionProvider`; `Flagship V2` on `CPUExecutionProvider` with `num_threads=6` and `CoreMLExecutionProvider` strictly excluded to preserve exact FP32 Flip-TTA parity):

| Component | Auto Backend on M1 Pro | Flip-TTA | Mean (ms) | Peak RSS (MiB) |
| :--- | :--- | :---: | ---: | ---: |
| **SCRFD-10G (`640×640`)** | ONNX Runtime CoreML (`1.94×` vs CPU) | — | **33.7** | — |
| **Flagship V2 (`224×224`, 96.71M)** | ONNX Runtime CPU (`6` threads, FP32) | Off (`B=1`) | **106.5** | **629** |

### Windows x86 CPU (`Intel Core i3-8130U`)

Measured in isolated subprocesses on **`Intel(R) Core(TM) i3-8130U CPU @ 2.20GHz`** (2C/4T, `3.86 GiB` RAM, Windows 10/11, Python `3.11.9`, `onnxruntime 1.20.1`, `openvino 2025.4.1`, `0` PyTorch imports, warm runs after 3 warmup passes):

| Component | Runtime Backend | Flip-TTA | Mean (ms) | p50 (ms) | p95 (ms) | Peak RSS (MiB) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| **SCRFD-10G (`640×640`)** | OpenVINO CPU (`f32`) | — | **220.45** | **198.10** | **286.08** | 180.9 |
| **SCRFD-10G (`640×640`)** | ONNX Runtime CPU | — | 232.63 | 215.74 | 312.49 | **168.0** |
| **Flagship V2 (`224×224`, 96.71M)** | OpenVINO CPU (`f32`) | Off (`B=1`) | **511.44** | **466.79** | 786.64 | 908.0 |
| **Flagship V2 (`224×224`, 96.71M)** | ONNX Runtime CPU | Off (`B=1`) | 522.35 | 479.50 | **680.24** | **816.9** |
| **Flagship V2 (`224×224`, 96.71M)** | OpenVINO CPU (`f32`) | On (`B=2`) | **795.71** | **758.60** | **978.07** | 949.0 |
| **Flagship V2 (`224×224`, 96.71M)** | ONNX Runtime CPU | On (`B=2`) | 1147.91 | 992.67 | 1736.45 | **860.5** |

> OpenVINO CPU runs strictly with `INFERENCE_PRECISION_HINT="f32"` and direct file-path `.ov_cache` blob compilation (numerical parity vs ORT CPU verified `< 1e-3y` age delta, `< 1e-4` gender delta, Re-ID cosine `> 0.9999`, and SCRFD 9-head max diff `< 1e-4`). OpenVINO CPU `f32` leads latency across all CPU modes (`SCRFD-10G`, `B=1`, and `B=2` Flip-TTA); `--backend onnxruntime` remains available when minimizing Peak RSS by ~90 MiB.

---

## Testing

```bash
pytest -q tests/
ruff check src/ tests/ run_client.py fetch_models.py
```

---

## License & Usage Scope

| Component | License Scope | Notes |
| :--- | :--- | :--- |
| Repository source code (`src/`, `run_client.py`, `fetch_models.py`) | Project repository license | Clean Torch-free inference & tracking runtime |
| **`SCRFD-10G`** pretrained weights (`scrfd_10g.onnx`) | **Non-Commercial Research Only** | InsightFace `buffalo_l` detection weights |
| **`CHRONOS-HybridNet V2 Flagship (p4)`** weights (`chronos_v2_flagship.onnx`) | **Non-Commercial Research Only** | Trained on `v3-rev3` mix including academic non-commercial datasets (`afad`, `imdb_clean`, `morph`) |
