"""Phase 2 CLI entrypoint for RoadSentinel Vision with Async ALPR & SQLite logging."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Sequence

import cv2
import numpy as np

from alpr.plate_recognizer import LicensePlateRecognizer
from detector.heatmap import CongestionHeatmap
from detector.violation_engine import TrafficViolationDetector
from storage.database import ViolationDatabase


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RoadSentinel Vision Phase 2: Violation Detector + Async ALPR + SQLite"
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Input video path or webcam index (e.g., 0).",
    )
    parser.add_argument(
        "--output",
        default="outputs/annotated_phase2.mp4",
        help="Output annotated video path (default: outputs/annotated_phase2.mp4).",
    )
    parser.add_argument(
        "--config",
        default="config/zones.json",
        help="Path to zones config JSON (default: config/zones.json).",
    )
    parser.add_argument(
        "--model",
        default="yolo11n.pt",
        help="YOLO model weights path or name (default: yolo11n.pt).",
    )
    parser.add_argument(
        "--evidence-dir",
        default="outputs/evidence",
        help="Directory to store violation snapshots (default: outputs/evidence).",
    )
    parser.add_argument(
        "--db",
        default="outputs/violations.db",
        help="SQLite database path (default: outputs/violations.db).",
    )
    parser.add_argument(
        "--heatmap-output",
        default="outputs/latest_heatmap.jpg",
        help="Path to save the final congestion heatmap image (default: outputs/latest_heatmap.jpg).",
    )
    parser.add_argument(
        "--heatmap-alpha",
        type=float,
        default=0.45,
        help="Alpha blend factor for congestion heatmap overlay (default: 0.45).",
    )
    parser.add_argument(
        "--no-heatmap",
        action="store_true",
        help="Disable congestion heatmap overlay on output video.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional frame limit (0 = unlimited).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    is_webcam = args.source.isdigit()
    source: int | str = int(args.source) if is_webcam else args.source

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Could not open video source: {args.source}", file=sys.stderr)
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        print(f"Error: Could not open VideoWriter at: {output_path}", file=sys.stderr)
        return 1

    db = ViolationDatabase(db_path=args.db)
    recognizer = LicensePlateRecognizer()
    detector = TrafficViolationDetector(
        model_path=args.model,
        config_path=args.config,
        evidence_dir=args.evidence_dir,
        fps=fps,
        plate_recognizer=recognizer,
        database=db,
        video_source=str(args.source),
        enable_async_alpr=True,
    )
    heatmap = CongestionHeatmap(frame_shape=(height, width))

    frame_count = 0
    total_triggered = 0
    last_raw_frame: np.ndarray | None = None
    start_wall = time.monotonic()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            last_raw_frame = frame
            timestamp_sec = (
                time.monotonic() - start_wall if is_webcam else frame_count / fps
            )
            annotated, vehicles, new_violations = detector.process_frame(
                frame,
                timestamp_sec=timestamp_sec,
                frame_idx=frame_count,
            )

            heatmap.update(frame.shape, vehicles)
            if not args.no_heatmap:
                annotated = heatmap.render_overlay(annotated, alpha=args.heatmap_alpha)

            writer.write(annotated)
            for evt in new_violations:
                total_triggered += 1
                print(
                    f"[VIOLATION QUEUED] frame={evt['frame_idx']} "
                    f"type={evt['violation_type']} id={evt['track_id']}"
                )

            frame_count += 1
            if args.max_frames > 0 and frame_count >= args.max_frames:
                break
    finally:
        cap.release()
        writer.release()
        detector.shutdown()

    # Save final congestion heatmap image, raw grid, and reference frame
    heatmap_out = Path(args.heatmap_output)
    heatmap_out.parent.mkdir(parents=True, exist_ok=True)
    base_frame = (
        last_raw_frame
        if last_raw_frame is not None
        else np.zeros((height, width, 3), dtype=np.uint8)
    )
    final_heatmap = heatmap.render_overlay(base_frame, alpha=args.heatmap_alpha)
    cv2.imwrite(str(heatmap_out), final_heatmap)
    cv2.imwrite(str(heatmap_out.with_name("latest_reference_frame.jpg")), base_frame)
    if heatmap.grid is not None:
        np.save(str(heatmap_out.with_suffix(".npy")), heatmap.grid)

    stats = db.get_summary_stats()
    db.close()

    print(
        f"Phase 2 Completed: {frame_count} frames processed | "
        f"{total_triggered} violations queued | db_stats={stats} | "
        f"heatmap={heatmap_out} | output={output_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
