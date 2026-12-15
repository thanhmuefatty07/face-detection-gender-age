"""
CHRONOS-HybridNet V2 Flagship + SCRFD-10G Real-Time HUD Client (Torch-Free)
===========================================================================
Clean webcam / video-file biometric overlay displaying calibrated Conformal-90
age ranges ONLY (e.g. `22-34y | Female 99%`) powered by:
  - SCRFD-10G (`models/scrfd_10g.onnx`, fixed 640x640 letterbox, fail-closed)
  - Exact unweighted REF_224 Umeyama alignment
  - CHRONOS-HybridNet V2 Flagship (`models/chronos_v2_flagship.onnx`, 96.71M)
  - ByteTracker (128-D Re-ID) + One-Euro landmark smoothing + TargetLocker

Controls:
  [Q] / [ESC]  Quit
  [R]          Reset tracker & temporal TargetLocker state
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List, Optional, Union

os.environ.setdefault("OPENCV_LOG_LEVEL", "OFF")
os.environ.setdefault("OPENCV_VIDEOIO_DEBUG", "0")

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2  # noqa: E402

from src.biometrics.models import DEFAULT_MODELS_DIR, ModelIntegrityError, ModelMissingError  # noqa: E402
from src.biometrics.pipeline import (  # noqa: E402
    AsyncBiometricPipeline,
    BiometricPipeline,
    draw_range_hud,
)


def _configure_stdio() -> None:
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _parse_source(raw: str) -> Union[int, str]:
    text = str(raw).strip()
    if text.lower() in ("auto", "default", ""):
        return 0
    try:
        return int(text)
    except ValueError:
        return text


def _open_capture(source: Union[int, str]) -> cv2.VideoCapture:
    if isinstance(source, int):
        if sys.platform == "win32":
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
            cap.release()
        elif sys.platform == "darwin":
            cap = cv2.VideoCapture(source, cv2.CAP_AVFOUNDATION)
            if cap.isOpened():
                return cap
            cap.release()
        return cv2.VideoCapture(source)
    return cv2.VideoCapture(source)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CHRONOS-HybridNet V2 Flagship + SCRFD-10G Real-Time Biometric HUD (Torch-Free)"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Camera index (e.g. '0', '1') or path/URL to video stream (default: '0').",
    )
    parser.add_argument(
        "--camera",
        type=str,
        default=None,
        help="Alias for --source.",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "openvino", "onnxruntime"],
        default="auto",
        help="Inference runtime backend (default: auto).",
    )
    tta_group = parser.add_mutually_exclusive_group()
    tta_group.add_argument("--flip-tta", action="store_true", dest="flip_tta", help="Enable horizontal Flip-TTA.")
    tta_group.add_argument(
        "--no-flip-tta", action="store_false", dest="flip_tta", help="Disable horizontal Flip-TTA (default)."
    )
    parser.set_defaults(flip_tta=False)
    parser.add_argument("--show-fps", action="store_true", help="Display live FPS and inference latency overlay.")
    parser.add_argument("--show-landmarks", action="store_true", help="Draw 5-point facial landmarks.")
    parser.add_argument("--conf", type=float, default=0.50, help="SCRFD-10G confidence threshold (default: 0.50).")
    parser.add_argument("--min-face", type=int, default=48, help="Minimum face box size in pixels (default: 48).")
    parser.add_argument("--max-targets", type=int, default=16, help="Maximum simultaneous tracked faces (default: 16).")
    parser.add_argument("--sync", action="store_true", help="Run inference synchronously on display thread.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame limit before exiting.")
    parser.add_argument("--no-display", action="store_true", help="Run headless without opening an OpenCV window.")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="Directory with verified models.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.max_frames is not None and int(args.max_frames) <= 0:
        print(f"[ERROR] --max-frames must be a positive integer, got {args.max_frames}", file=sys.stderr)
        return 2

    source_raw = args.camera if args.camera is not None else args.source
    source = _parse_source(source_raw)

    try:
        pipeline = BiometricPipeline(
            models_dir=args.models_dir,
            backend=args.backend,
            conf_threshold=args.conf,
            min_face_px=args.min_face,
            flip_tta=args.flip_tta,
            max_targets=args.max_targets,
        )
    except (ModelMissingError, ModelIntegrityError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    cap = _open_capture(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video/camera source: {source!r}", file=sys.stderr)
        return 1

    print("=" * 70)
    print("CHRONOS-HybridNet V2 Flagship + SCRFD-10G (100% Torch-Free)")
    print(f"  Detector  : SCRFD-10G [{pipeline.detector.backend_name}]")
    print(f"  Estimator : Flagship V2 [{pipeline.estimator.backend_name}] | flip_tta={args.flip_tta}")
    print(f"  Source    : {source!r} | Range-Only Conformal-90 HUD")
    print("  Controls  : [Q]/[ESC] Quit | [R] Reset Locks")
    print("=" * 70)

    is_video_file = isinstance(source, str) and Path(source).is_file()
    use_async = (not args.sync) and (not is_video_file) and (not args.no_display)
    async_runner = AsyncBiometricPipeline(pipeline) if use_async else None

    win_name = "CHRONOS V2 Flagship - Range-Only Biometric HUD"
    frame_count = 0
    fps_ema = 0.0
    last_t = time.monotonic()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            now = time.monotonic()
            dt = max(1e-4, now - last_t)
            last_t = now
            inst_fps = 1.0 / dt
            fps_ema = inst_fps if frame_count == 0 else (0.15 * inst_fps + 0.85 * fps_ema)

            if async_runner is not None:
                async_runner.submit(frame, timestamp=now)
                faces, infer_ms = async_runner.latest()
            else:
                t0 = time.perf_counter()
                faces = pipeline.process_frame(frame, timestamp=now)
                infer_ms = (time.perf_counter() - t0) * 1000.0

            frame_count += 1

            if not args.no_display:
                rendered = draw_range_hud(
                    frame,
                    faces,
                    fps=(fps_ema if args.show_fps else None),
                    infer_ms=(infer_ms if args.show_fps else None),
                    draw_landmarks=args.show_landmarks,
                )
                cv2.imshow(win_name, rendered)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("r"), ord("R")):
                    if async_runner is not None:
                        async_runner.reset_tracking()
                    else:
                        pipeline.reset_tracking()
                try:
                    if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except Exception:
                    pass

            if args.max_frames is not None and frame_count >= int(args.max_frames):
                break
    except KeyboardInterrupt:
        pass
    finally:
        if async_runner is not None:
            async_runner.close()
        cap.release()
        if not args.no_display:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    if frame_count == 0:
        print(f"[ERROR] Source yielded zero decodable frames: {source!r}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
