"""
CHRONOS-HybridNet V2 Flagship + SCRFD-10G Real-Time HUD Client (Torch-Free)
===========================================================================
Clean webcam / video-file biometric overlay displaying calibrated range-only
age intervals (default: Tight <=5y [P25, P75] IQR, switchable live to 23-Bracket
or Conformal-90) powered by:
  - SCRFD-10G (`models/scrfd_10g.onnx`, fixed 640x640 letterbox, fail-closed)
  - Exact unweighted REF_224 Umeyama alignment
  - CHRONOS-HybridNet V2 Flagship (`models/chronos_v2_flagship.onnx`, 96.71M)
  - ByteTracker (Tier-2 IoU + 128-D Re-ID) + One-Euro landmarks + TargetLocker

Controls:
  [Q] / [ESC]  Quit
  [A]          Cycle age mode (Tight <=5y -> Bracket 23 -> Conformal 90%)
  [M]          Toggle horizontal webcam mirror (resets tracker)
  [R]          Reset tracker & temporal TargetLocker state
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
import time
import urllib.parse
from pathlib import Path
from typing import List, Optional, Tuple, Union

os.environ.setdefault("OPENCV_LOG_LEVEL", "OFF")
os.environ.setdefault("OPENCV_VIDEOIO_DEBUG", "0")

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.biometrics.models import DEFAULT_MODELS_DIR, ModelIntegrityError, ModelMissingError  # noqa: E402
from src.biometrics.pipeline import (  # noqa: E402
    AsyncBiometricPipeline,
    BiometricPipeline,
    draw_range_hud,
)
from src.biometrics.types import VALID_AGE_DISPLAY_MODES  # noqa: E402

_ALLOWED_NETWORK_SCHEMES = frozenset({"rtsp", "rtsps", "http", "https"})
_BLOCKED_SOURCE_PREFIXES = (
    "file:",
    "concat:",
    "subfile:",
    "pipe:",
    "data:",
    "fd:",
    "crypto:",
    "cache:",
    "gstreamer:",
)
_SCHEME_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]{1,}):")


def _configure_stdio() -> None:
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _parse_source(raw: str, *, allow_network_source: bool = False) -> Union[int, str]:
    """
    Parses and security-validates `--source` / `--camera` upfront BEFORE loading models.
    Rejects NUL bytes, negative camera indices, dangerous OpenCV/FFmpeg URI schemes,
    GStreamer pipelines (`!`), and network URLs unless `--allow-network-source` is passed.
    """
    raw_str = str(raw)
    if "\x00" in raw_str:
        raise ValueError("Source contains an illegal NUL byte.")

    text = raw_str.strip()
    if text.lower() in ("auto", "default", ""):
        return 0

    if re.fullmatch(r"[+-]?\d+", text):
        cam_idx = int(text)
        if cam_idx < 0:
            raise ValueError(f"Camera index must be a non-negative integer, got {cam_idx}.")
        return cam_idx

    lower = text.lower()
    for blocked in _BLOCKED_SOURCE_PREFIXES:
        if lower.startswith(blocked):
            raise ValueError(f"Disallowed video source scheme ({blocked}): {text!r}")

    scheme_match = _SCHEME_RE.match(text)
    if "://" in text or scheme_match is not None:
        parsed = urllib.parse.urlparse(text)
        scheme = parsed.scheme.lower()
        if scheme in _ALLOWED_NETWORK_SCHEMES:
            if not allow_network_source:
                raise ValueError(
                    f"Network source ({scheme}://) is blocked by default for security; "
                    "pass --allow-network-source to explicitly permit network streams."
                )
            if not parsed.hostname or any(ch.isspace() for ch in text):
                raise ValueError(f"Invalid network stream URL: {text!r}")
            return text
        raise ValueError(f"Unsupported or disallowed video source scheme ({scheme or 'unknown'}): {text!r}")

    if "!" in text:
        # Block OpenCV GStreamer pipeline specifications (e.g. `videotestsrc ! appsink`)
        if " ! " in text or not Path(text).is_file():
            raise ValueError(f"GStreamer pipeline syntax ('!') is not permitted in --source: {text!r}")

    src_path = Path(text)
    if not src_path.exists():
        raise FileNotFoundError(f"Local video source does not exist: {text!r}")
    if not src_path.is_file():
        raise ValueError(f"Local video source is not a regular file: {text!r}")
    return str(src_path)


def _resolve_mirror(mirror_arg: Optional[bool], source: Union[int, str]) -> bool:
    """Auto-enables mirror for live webcams (`int`), disables for video files/streams unless overridden."""
    if mirror_arg is not None:
        return bool(mirror_arg)
    return isinstance(source, int)


def _warmup_webcam_frame(
    cap: cv2.VideoCapture,
    retries: int = 20,
    delay_s: float = 0.02,
) -> Optional[np.ndarray]:
    """Reads up to `retries` frames during webcam startup warmup and returns the first valid frame."""
    for _ in range(max(1, int(retries))):
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            return frame
        time.sleep(delay_s)
    return None


def _open_capture(source: Union[int, str]) -> Tuple[cv2.VideoCapture, Optional[np.ndarray]]:
    """
    Opens a webcam or video file capture handle and verifies live webcam frame delivery
    (Windows CAP_DSHOW -> CAP_MSMF fallback, CAP_PROP_BUFFERSIZE=1, macOS AVFoundation).
    Returns `(cap, prefetched_first_frame)`.
    """
    if isinstance(source, int):
        backends: List[Optional[int]]
        if sys.platform == "win32":
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, None]
        elif sys.platform == "darwin":
            backends = [cv2.CAP_AVFOUNDATION, None]
        else:
            backends = [None]

        last_cap: Optional[cv2.VideoCapture] = None
        for api in backends:
            cap = cv2.VideoCapture(source) if api is None else cv2.VideoCapture(source, api)
            if not cap.isOpened():
                cap.release()
                continue
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            first_frame = _warmup_webcam_frame(cap, retries=20, delay_s=0.02)
            if first_frame is not None:
                return cap, first_frame
            cap.release()
            last_cap = cap
        return (last_cap if last_cap is not None else cv2.VideoCapture()), None

    return cv2.VideoCapture(source), None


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
        "--allow-network-source",
        action="store_true",
        help="Explicitly allow rtsp://, rtsps://, http://, or https:// network streams.",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "openvino", "onnxruntime"],
        default="auto",
        help="Inference runtime backend (default: auto).",
    )
    parser.add_argument(
        "--age-mode",
        choices=list(VALID_AGE_DISPLAY_MODES),
        default="tight",
        help="Age interval display mode: 'tight' (<=5y [P25,P75] IQR, default), 'bracket' (23 groups), or 'conformal90'.",
    )
    mirror_group = parser.add_mutually_exclusive_group()
    mirror_group.add_argument(
        "--mirror",
        action="store_true",
        dest="mirror",
        help="Force horizontal mirror flip ON (default: ON for live webcams, OFF for video files).",
    )
    mirror_group.add_argument(
        "--no-mirror",
        action="store_false",
        dest="mirror",
        help="Force horizontal mirror flip OFF.",
    )
    parser.set_defaults(mirror=None)
    tta_group = parser.add_mutually_exclusive_group()
    tta_group.add_argument("--flip-tta", action="store_true", dest="flip_tta", help="Enable horizontal Flip-TTA.")
    tta_group.add_argument(
        "--no-flip-tta", action="store_false", dest="flip_tta", help="Disable horizontal Flip-TTA (default)."
    )
    parser.set_defaults(flip_tta=False)
    parser.add_argument("--show-fps", action="store_true", help="Display live FPS, inference latency & active mode.")
    parser.add_argument("--show-landmarks", action="store_true", help="Draw 5-point facial landmarks.")
    parser.add_argument("--conf", type=float, default=0.50, help="SCRFD-10G confidence threshold (default: 0.50).")
    parser.add_argument("--min-face", type=int, default=48, help="Minimum face box size in pixels (default: 48).")
    parser.add_argument("--max-targets", type=int, default=16, help="Maximum simultaneous tracked faces (default: 16).")
    parser.add_argument("--sync", action="store_true", help="Run inference synchronously on display thread.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame limit before exiting.")
    parser.add_argument("--no-display", action="store_true", help="Run headless without opening an OpenCV window.")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="Directory with verified models.")
    return parser


def _validate_cli_args(args: argparse.Namespace) -> Optional[str]:
    if "\x00" in os.fspath(args.models_dir):
        return "--models-dir contains an illegal NUL byte."
    if not math.isfinite(float(args.conf)) or not (0.0 < float(args.conf) <= 1.0):
        return f"--conf must be a finite float in (0, 1], got {args.conf!r}"
    if int(args.min_face) < 1:
        return f"--min-face must be >= 1, got {args.min_face!r}"
    if int(args.max_targets) < 1:
        return f"--max-targets must be >= 1, got {args.max_targets!r}"
    if args.max_frames is not None and int(args.max_frames) <= 0:
        return f"--max-frames must be a positive integer, got {args.max_frames!r}"
    return None


def main(argv: Optional[List[str]] = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)

    # 1. Validate ALL flags and `--source` BEFORE loading the 387 MiB Flagship model
    err_msg = _validate_cli_args(args)
    if err_msg is not None:
        print(f"[ERROR] {err_msg}", file=sys.stderr)
        return 2

    source_raw = args.camera if args.camera is not None else args.source
    try:
        source = _parse_source(source_raw, allow_network_source=bool(args.allow_network_source))
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    # 2. Open & verify camera/video source BEFORE loading the 387 MiB Flagship model
    cap, prefetched_frame = _open_capture(source)
    if not cap.isOpened():
        cap.release()
        print(f"[ERROR] Could not open video/camera source: {source!r}", file=sys.stderr)
        if isinstance(source, int) and sys.platform == "darwin":
            print(
                "[HINT]  On macOS, grant camera permission in: "
                "System Settings > Privacy & Security > Camera",
                file=sys.stderr,
            )
        return 1

    try:
        pipeline = BiometricPipeline(
            models_dir=args.models_dir,
            backend=args.backend,
            conf_threshold=args.conf,
            min_face_px=args.min_face,
            flip_tta=args.flip_tta,
            max_targets=args.max_targets,
            age_mode=args.age_mode,
        )
    except (ModelMissingError, ModelIntegrityError) as exc:
        cap.release()
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        cap.release()
        print(f"[ERROR] Failed to initialize biometric pipeline: {exc}", file=sys.stderr)
        return 1

    age_mode: str = str(args.age_mode)
    mirrored: bool = _resolve_mirror(args.mirror, source)
    is_live_camera = isinstance(source, int)

    print("=" * 72)
    print("CHRONOS-HybridNet V2 Flagship + SCRFD-10G (100% Torch-Free)")
    print(f"  Detector  : SCRFD-10G [{pipeline.detector.backend_name}]")
    print(f"  Estimator : Flagship V2 [{pipeline.estimator.backend_name}] | flip_tta={args.flip_tta}")
    print(f"  Source    : {source!r} | age_mode={age_mode} | mirror={mirrored}")
    print("  Controls  : [Q]/[ESC] Quit | [A] Age Mode | [M] Mirror | [R] Reset Locks")
    print("=" * 72)

    is_video_file = isinstance(source, str) and Path(source).is_file()
    use_async = (not args.sync) and (not is_video_file) and (not args.no_display)
    async_runner = AsyncBiometricPipeline(pipeline) if use_async else None

    win_name = "CHRONOS V2 Flagship - Range-Only Biometric HUD"
    if not args.no_display:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    frame_count = 0
    fps_ema = 0.0
    last_t = time.monotonic()
    consecutive_failures = 0
    max_consecutive_failures = 20 if is_live_camera else 1
    exit_code = 0

    try:
        while True:
            if prefetched_frame is not None:
                ok, frame = True, prefetched_frame
                prefetched_frame = None
            else:
                ok, frame = cap.read()

            if not ok or frame is None or frame.size == 0:
                consecutive_failures += 1
                if consecutive_failures >= max_consecutive_failures:
                    break
                time.sleep(0.02)
                continue
            consecutive_failures = 0

            # Flip BEFORE inference & HUD drawing so webcam feels like a mirror while HUD text stays legible!
            if mirrored:
                frame = cv2.flip(frame, 1)

            now = time.monotonic()
            dt = max(1e-4, now - last_t)
            last_t = now
            inst_fps = 1.0 / dt
            fps_ema = inst_fps if frame_count == 0 else (0.15 * inst_fps + 0.85 * fps_ema)

            if async_runner is not None:
                worker_err = async_runner.last_error
                if worker_err is not None:
                    print(f"[ERROR] Background inference worker failed: {worker_err}", file=sys.stderr)
                    exit_code = 1
                    break
                async_runner.submit(frame, timestamp=now)
                faces, infer_ms = async_runner.latest()
            else:
                t0 = time.perf_counter()
                try:
                    faces = pipeline.process_frame(frame, timestamp=now)
                except Exception as exc:
                    print(f"[ERROR] Frame inference failed: {exc}", file=sys.stderr)
                    exit_code = 1
                    break
                infer_ms = (time.perf_counter() - t0) * 1000.0

            frame_count += 1

            if not args.no_display:
                rendered = draw_range_hud(
                    frame,
                    faces,
                    fps=(fps_ema if args.show_fps else None),
                    infer_ms=(infer_ms if args.show_fps else None),
                    draw_landmarks=args.show_landmarks,
                    age_mode=age_mode,
                    mirrored=mirrored,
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
                elif key in (ord("a"), ord("A")):
                    cur_idx = VALID_AGE_DISPLAY_MODES.index(age_mode)
                    age_mode = VALID_AGE_DISPLAY_MODES[(cur_idx + 1) % len(VALID_AGE_DISPLAY_MODES)]
                elif key in (ord("m"), ord("M")):
                    mirrored = not mirrored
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
            if exit_code == 0 and async_runner.last_error is not None:
                print(
                    f"[ERROR] Background inference worker failed: {async_runner.last_error}",
                    file=sys.stderr,
                )
                exit_code = 1
        cap.release()
        if not args.no_display:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    if exit_code != 0:
        return exit_code

    if frame_count == 0:
        print(f"[ERROR] Source yielded zero decodable frames: {source!r}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
