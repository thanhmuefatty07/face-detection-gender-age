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
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("OPENCV_LOG_LEVEL", "OFF")
os.environ.setdefault("OPENCV_VIDEOIO_DEBUG", "0")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from .models import DEFAULT_MODELS_DIR, ModelIntegrityError, ModelMissingError  # noqa: E402
from .pipeline import BiometricPipeline, draw_range_hud  # noqa: E402

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"})


def _configure_stdio() -> None:
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _read_image_bgr(img_path: Path) -> Optional[np.ndarray]:
    """Reads an image file robustly, including non-ASCII / Unicode Windows paths."""
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is not None and bgr.size > 0:
        return bgr
    try:
        raw = img_path.read_bytes()
    except OSError:
        return None
    if not raw:
        return None
    buf = np.frombuffer(raw, dtype=np.uint8)
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if decoded is None or decoded.size == 0:
        return None
    return decoded


def _write_image_bgr(output_path: Path, image_bgr: np.ndarray) -> None:
    """Writes an annotated image robustly, including non-ASCII / Unicode Windows paths."""
    if output_path.exists() and output_path.is_dir():
        raise OSError(f"Output image path is an existing directory: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ext = output_path.suffix or ".png"
    ok, encoded = cv2.imencode(ext, image_bgr)
    if not ok:
        raise OSError(f"Failed to encode annotated image ({ext}) for: {output_path}")
    output_path.write_bytes(encoded.tobytes())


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
        annotated = draw_range_hud(bgr, faces)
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
) -> Dict[str, Any]:
    if max_frames is not None and int(max_frames) <= 0:
        raise ValueError(f"--max-frames must be a positive integer, got {max_frames}")
    if output_path is not None and output_path.exists() and output_path.is_dir():
        raise OSError(f"Output video path is an existing directory: {output_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video file: {video_path}")

    writer = None
    frame_idx = 0
    frame_records: List[Dict[str, Any]] = []
    pipeline.reset_tracking()
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 0.0 or fps > 240.0:
            fps = 25.0

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if output_path is not None and writer is None:
                fh, fw = int(frame.shape[0]), int(frame.shape[1])
                output_path.parent.mkdir(parents=True, exist_ok=True)
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(output_path), fourcc, fps, (fw, fh))
                if not writer.isOpened():
                    raise OSError(f"Failed to open video writer for: {output_path}")
            ts = float(frame_idx) / fps
            faces = pipeline.process_frame(frame, timestamp=ts, flip_tta=flip_tta)
            if writer is not None:
                writer.write(draw_range_hud(frame, faces))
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
        "frames": frame_records,
    }


def _print_human_summary(record: Dict[str, Any]) -> None:
    if "frames_processed" in record:
        total_dets = sum(int(f["num_faces"]) for f in record["frames"])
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
    tta_group = parser.add_mutually_exclusive_group()
    tta_group.add_argument("--flip-tta", action="store_true", dest="flip_tta", help="Enable horizontal Flip-TTA.")
    tta_group.add_argument(
        "--no-flip-tta", action="store_false", dest="flip_tta", help="Disable horizontal Flip-TTA (default)."
    )
    parser.set_defaults(flip_tta=False)
    parser.add_argument("--conf", type=float, default=0.50, help="SCRFD-10G confidence threshold (default: 0.50).")
    parser.add_argument("--min-face", type=int, default=48, help="Minimum face box size in pixels (default: 48).")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap when processing video.")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="Directory with verified models.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)

    target_path = args.input if args.input is not None else args.image
    if target_path is None:
        parser.print_help()
        return 2

    if not target_path.exists():
        print(f"Error: input path does not exist: {target_path}", file=sys.stderr)
        return 1

    try:
        pipeline = BiometricPipeline(
            models_dir=args.models_dir,
            backend=args.backend,
            conf_threshold=args.conf,
            min_face_px=args.min_face,
            flip_tta=args.flip_tta,
        )
    except (ModelMissingError, ModelIntegrityError) as exc:
        print(f"Model error: {exc}", file=sys.stderr)
        return 1

    try:
        if target_path.is_dir():
            image_files = sorted(
                p for p in target_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not image_files:
                print(f"Error: no supported image files found in directory: {target_path}", file=sys.stderr)
                return 1
            records = []
            for img_p in image_files:
                out_p = (args.output / img_p.name) if args.output is not None else None
                records.append(_process_single_image(pipeline, img_p, output_path=out_p, flip_tta=args.flip_tta))
            if args.as_json:
                print(json.dumps({"results": records}, indent=2))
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
            )
        else:
            rec = _process_single_image(pipeline, target_path, output_path=args.output, flip_tta=args.flip_tta)

        if args.as_json:
            print(json.dumps(rec, indent=2))
        else:
            _print_human_summary(rec)
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
