"""
Clean Single-Image / Folder / Video CLI for CHRONOS-HybridNet V2 Flagship
=========================================================================
Usage:
    python -m src.biometrics.cli path/to/face.jpg
    python -m src.biometrics.cli path/to/face.jpg --json
    python -m src.biometrics.cli path/to/face.jpg --output annotated.jpg
    python -m src.biometrics.cli path/to/folder/ --json
    python -m src.biometrics.cli path/to/video.mp4 --output annotated.mp4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OPENCV_LOG_LEVEL", "OFF")
os.environ.setdefault("OPENCV_VIDEOIO_DEBUG", "0")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from .models import (  # noqa: E402
    DEFAULT_MODELS_DIR,
    ModelIntegrityError,
    ModelMissingError,
    _is_exempt_macos_system_link,
    is_symlink_or_junction,
)
from .pipeline import BiometricPipeline, draw_range_hud  # noqa: E402
from .types import VALID_AGE_DISPLAY_MODES  # noqa: E402

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"})
_MAX_IMAGE_FALLBACK_BYTES: int = 64 * 1024 * 1024  # 64 MiB


def _configure_stdio() -> None:
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _read_image_bgr(img_path: Path) -> Optional[np.ndarray]:
    """Reads an image file robustly, including non-ASCII / Unicode Windows paths (64 MiB fallback cap)."""
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is not None and bgr.size > 0:
        return bgr
    try:
        st = img_path.stat()
        if st.st_size <= 0 or st.st_size > _MAX_IMAGE_FALLBACK_BYTES:
            return None
        with open(img_path, "rb") as handle:
            raw = handle.read(_MAX_IMAGE_FALLBACK_BYTES + 1)
    except OSError:
        return None
    if not raw or len(raw) > _MAX_IMAGE_FALLBACK_BYTES:
        return None
    buf = np.frombuffer(raw, dtype=np.uint8)
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if decoded is None or decoded.size == 0:
        return None
    return decoded


def _assert_safe_output_path(output_path: Path, is_dir_output: bool = False) -> None:
    raw_str = os.fspath(output_path)
    if "\x00" in raw_str:
        raise OSError("Output path contains an illegal NUL byte.")
    if is_symlink_or_junction(output_path) or is_symlink_or_junction(output_path.parent):
        raise OSError(f"Refusing to write output through symlink or junction: {output_path}")

    # Check EVERY ancestor component lexically (including prefixes before any '..' segment)
    # so symlink/junction ancestors at any depth cannot be bypassed while preserving benign '../out.jpg'.
    base = Path(raw_str)
    if base.is_absolute():
        parts = base.parts
        cursor = Path(parts[0])
        rest = parts[1:]
    else:
        cwd_parts = Path(os.getcwd()).parts
        cursor = Path(cwd_parts[0])
        for part in cwd_parts[1:]:
            cursor = cursor / part
            if not _is_exempt_macos_system_link(cursor) and is_symlink_or_junction(cursor):
                raise OSError(f"Refusing to write output through symlink or junction: {cursor}")
        rest = base.parts

    for part in rest:
        if part == ".":
            continue
        if part == "..":
            cursor = cursor.parent
            if not _is_exempt_macos_system_link(cursor) and is_symlink_or_junction(cursor):
                raise OSError(f"Refusing to write output through symlink or junction: {cursor}")
            continue
        cursor = cursor / part
        if not _is_exempt_macos_system_link(cursor) and is_symlink_or_junction(cursor):
            raise OSError(f"Refusing to write output through symlink or junction: {cursor}")

    if is_dir_output:
        if output_path.exists() and not output_path.is_dir():
            raise OSError(f"Output path must be a directory for folder input: {output_path}")
    else:
        if output_path.exists() and output_path.is_dir():
            raise OSError(f"Output path is an existing directory: {output_path}")


def _write_image_bgr(output_path: Path, image_bgr: np.ndarray) -> None:
    """Writes an annotated image atomically via a sibling temp file, rejecting symlinks/junctions and supporting Unicode paths."""
    _assert_safe_output_path(output_path, is_dir_output=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _assert_safe_output_path(output_path, is_dir_output=False)
    ext = output_path.suffix or ".png"
    try:
        ok, encoded = cv2.imencode(ext, image_bgr)
    except cv2.error as exc:
        raise OSError(f"Failed to encode annotated image ({ext}) for: {output_path}") from exc
    if not ok:
        raise OSError(f"Failed to encode annotated image ({ext}) for: {output_path}")
    payload = encoded.tobytes()
    # Keep temp filename short so valid long output names (near 255-char FS limit) never hit ENAMETOOLONG
    safe_prefix = f".{output_path.stem[:48] or 'img'}.tmp."
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=safe_prefix,
            dir=str(output_path.parent),
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
        _assert_safe_output_path(output_path, is_dir_output=False)
        os.replace(tmp_path, output_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _fourcc_for_video_path(output_path: Path) -> int:
    ext = output_path.suffix.lower()
    if ext == ".avi":
        return cv2.VideoWriter_fourcc(*"MJPG")
    return cv2.VideoWriter_fourcc(*"mp4v")


def _process_single_image(
    pipeline: BiometricPipeline,
    img_path: Path,
    output_path: Optional[Path] = None,
    flip_tta: bool = False,
) -> Dict[str, Any]:
    bgr = _read_image_bgr(img_path)
    if bgr is None or bgr.size == 0:
        raise ValueError(f"Failed to decode image (unreadable or corrupt file): {img_path}")

    faces = pipeline.process_image(bgr, flip_tta=flip_tta)
    if output_path is not None:
        annotated = draw_range_hud(bgr, faces, age_mode=pipeline.age_mode)
        _write_image_bgr(output_path, annotated)

    return {
        "source": str(img_path),
        "width": int(bgr.shape[1]),
        "height": int(bgr.shape[0]),
        "num_faces": len(faces),
        "faces": [f.to_dict() for f in faces],
    }


def _process_video(
    pipeline: BiometricPipeline,
    video_path: Path,
    output_path: Optional[Path] = None,
    flip_tta: bool = False,
    max_frames: Optional[int] = None,
    collect_frames: bool = True,
) -> Dict[str, Any]:
    if max_frames is not None and int(max_frames) <= 0:
        raise ValueError(f"--max-frames must be a positive integer, got {max_frames}")
    if output_path is not None:
        _assert_safe_output_path(output_path, is_dir_output=False)
        if os.path.normcase(str(output_path.resolve())) == os.path.normcase(str(video_path.resolve())):
            raise ValueError(f"Output video path must not overwrite source video: {output_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video file: {video_path}")

    writer = None
    frame_idx = 0
    total_observations = 0
    frame_records: List[Dict[str, Any]] = []
    pipeline.reset_tracking()
    try:
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps = raw_fps if (math.isfinite(raw_fps) and 0.0 < raw_fps <= 240.0) else 25.0

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if output_path is not None and writer is None:
                fh, fw = int(frame.shape[0]), int(frame.shape[1])
                output_path.parent.mkdir(parents=True, exist_ok=True)
                _assert_safe_output_path(output_path, is_dir_output=False)
                fourcc = _fourcc_for_video_path(output_path)
                writer = cv2.VideoWriter(str(output_path), fourcc, fps, (fw, fh))
                if not writer.isOpened():
                    raise OSError(f"Failed to open video writer for: {output_path}")
            ts = float(frame_idx) / fps
            faces = pipeline.process_frame(frame, timestamp=ts, flip_tta=flip_tta)
            if writer is not None:
                writer.write(draw_range_hud(frame, faces, age_mode=pipeline.age_mode))
            total_observations += len(faces)
            if collect_frames:
                frame_records.append(
                    {
                        "frame_index": frame_idx,
                        "num_faces": len(faces),
                        "faces": [f.to_dict() for f in faces],
                    }
                )
            frame_idx += 1
            if max_frames is not None and frame_idx >= int(max_frames):
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if frame_idx == 0:
        raise ValueError(f"Video contained zero decodable frames: {video_path}")

    return {
        "source": str(video_path),
        "frames_processed": frame_idx,
        "total_face_observations": total_observations,
        "frames": frame_records,
    }


def _print_human_summary(record: Dict[str, Any]) -> None:
    if "frames_processed" in record:
        total_dets = int(
            record.get(
                "total_face_observations",
                sum(int(f["num_faces"]) for f in record.get("frames", [])),
            )
        )
        print(
            f"[CHRONOS V2] {Path(record['source']).name}: "
            f"{record['frames_processed']} frames, {total_dets} face observations"
        )
        return

    src_name = Path(record["source"]).name
    faces = record["faces"]
    print(f"[CHRONOS V2] {src_name} ({record['width']}x{record['height']}) — {len(faces)} face(s)")
    for idx, face in enumerate(faces, start=1):
        bbox = face["bbox"]
        label = face.get("hud_label") or f"{face['age_range_label']} | {face['gender']}"
        print(
            f"  #{idx}: {label}  "
            f"[bracket={face['age_bracket_23']}, box=({bbox['x1']:.0f},{bbox['y1']:.0f},{bbox['x2']:.0f},{bbox['y2']:.0f})]"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CHRONOS-HybridNet V2 Flagship + SCRFD-10G Torch-Free Biometric CLI"
    )
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=None,
        help="Path to an image file, folder of images, or video file.",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Alias for positional image path.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print structured JSON output.")
    parser.add_argument("--output", type=Path, default=None, help="Save annotated image/video or folder output.")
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
    tta_group = parser.add_mutually_exclusive_group()
    tta_group.add_argument("--flip-tta", action="store_true", dest="flip_tta", help="Enable horizontal Flip-TTA.")
    tta_group.add_argument(
        "--no-flip-tta", action="store_false", dest="flip_tta", help="Disable horizontal Flip-TTA (default)."
    )
    parser.set_defaults(flip_tta=False)
    parser.add_argument("--conf", type=float, default=0.50, help="SCRFD-10G confidence threshold (default: 0.50).")
    parser.add_argument("--min-face", type=int, default=48, help="Minimum face box size in pixels (default: 48).")
    parser.add_argument("--max-targets", type=int, default=16, help="Maximum simultaneous tracked faces (default: 16).")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap when processing video.")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="Directory with verified models.")
    return parser


def _validate_args_and_paths(
    args: argparse.Namespace,
    target_path: Path,
) -> Optional[Tuple[int, str]]:
    if "\x00" in os.fspath(target_path):
        return 2, "Error: input path contains an illegal NUL byte."
    if args.output is not None and "\x00" in os.fspath(args.output):
        return 2, "Error: --output path contains an illegal NUL byte."
    if "\x00" in os.fspath(args.models_dir):
        return 2, "Error: --models-dir path contains an illegal NUL byte."

    if not math.isfinite(float(args.conf)) or not (0.0 < float(args.conf) <= 1.0):
        return 2, f"Error: --conf must be a finite float in (0, 1], got {args.conf!r}"
    if int(args.min_face) < 1:
        return 2, f"Error: --min-face must be >= 1, got {args.min_face!r}"
    if int(args.max_targets) < 1:
        return 2, f"Error: --max-targets must be >= 1, got {args.max_targets!r}"
    if args.max_frames is not None and int(args.max_frames) <= 0:
        return 2, f"Error: --max-frames must be a positive integer, got {args.max_frames!r}"

    if not target_path.exists():
        return 1, f"Error: input path does not exist: {target_path}"

    is_dir_input = target_path.is_dir()
    if args.output is not None:
        try:
            _assert_safe_output_path(args.output, is_dir_output=is_dir_input)
        except OSError as exc:
            return 2, f"Error: {exc}"
        if os.path.normcase(str(args.output.resolve())) == os.path.normcase(str(target_path.resolve())):
            return 2, f"Error: --output must not overwrite the input path: {args.output}"

    return None


def main(argv: Optional[List[str]] = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.input is not None and args.image is not None:
        print("Error: specify either positional 'input' or '--image', not both.", file=sys.stderr)
        return 2

    target_path = args.input if args.input is not None else args.image
    if target_path is None:
        parser.print_help()
        return 2

    # Validate ALL flags & paths BEFORE loading the 387 MiB Flagship model
    validation_err = _validate_args_and_paths(args, target_path)
    if validation_err is not None:
        rc, msg = validation_err
        print(msg, file=sys.stderr)
        return rc

    image_files: List[Path] = []
    if target_path.is_dir():
        image_files = sorted(
            p for p in target_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not image_files:
            print(f"Error: no supported image files found in directory: {target_path}", file=sys.stderr)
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
        print(f"Model error: {exc}", file=sys.stderr)
        return 1

    try:
        if target_path.is_dir():
            records = []
            for img_p in image_files:
                out_p = (args.output / img_p.name) if args.output is not None else None
                records.append(_process_single_image(pipeline, img_p, output_path=out_p, flip_tta=args.flip_tta))
            if args.as_json:
                print(json.dumps({"results": records}, indent=2, allow_nan=False))
            else:
                for rec in records:
                    _print_human_summary(rec)
            return 0

        suffix = target_path.suffix.lower()
        if suffix in VIDEO_EXTENSIONS:
            rec = _process_video(
                pipeline,
                target_path,
                output_path=args.output,
                flip_tta=args.flip_tta,
                max_frames=args.max_frames,
                collect_frames=bool(args.as_json),
            )
        else:
            rec = _process_single_image(pipeline, target_path, output_path=args.output, flip_tta=args.flip_tta)

        if args.as_json:
            print(json.dumps(rec, indent=2, allow_nan=False))
        else:
            _print_human_summary(rec)
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
