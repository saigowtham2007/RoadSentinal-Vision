"""Interactive zone calibration tool for RoadSentinel Vision.

Loads the first frame of a video and lets the user left-click polygon vertices
and right-click to save the polygon into ``config/zones.json``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np


DEFAULT_CONFIG: Dict[str, Any] = {
    "no_parking_polygons": [],
    "lane_zones": [],
    "thresholds": {
        "parking_dwell_seconds": 15.0,
        "wrong_side_cos_sim": -0.5,
        "min_frames_for_alert": 5,
        "conf_threshold": 0.4,
    },
}


def normalize_vector(vec: Sequence[float]) -> List[float]:
    """Return a unit 2D vector [vx, vy], defaulting to [0.0, -1.0] if zero."""
    vx, vy = float(vec[0]), float(vec[1])
    norm = math.hypot(vx, vy)
    if norm < 1e-8:
        return [0.0, -1.0]
    return [round(vx / norm, 6), round(vy / norm, 6)]


def load_zones_config(config_path: Path) -> Dict[str, Any]:
    """Load an existing zones config JSON or return a fresh default structure."""
    if not config_path.exists():
        return json.loads(json.dumps(DEFAULT_CONFIG))

    with config_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    data.setdefault("no_parking_polygons", [])
    data.setdefault("lane_zones", [])
    thresholds = data.setdefault("thresholds", {})
    for key, val in DEFAULT_CONFIG["thresholds"].items():
        thresholds.setdefault(key, val)
    return data


def save_polygon_to_config(
    config_path: Path,
    polygon: List[List[int]],
    zone_type: str = "no_parking",
    lane_name: str = "lane_1",
    expected_vector: Sequence[float] = (0.0, -1.0),
) -> Dict[str, Any]:
    """Persist a calibrated polygon into ``config/zones.json`` cleanly."""
    if len(polygon) < 3:
        raise ValueError("A polygon requires at least 3 vertices.")

    config = load_zones_config(config_path)
    clean_poly = [[int(pt[0]), int(pt[1])] for pt in polygon]

    if zone_type == "no_parking":
        config["no_parking_polygons"].append(clean_poly)
    elif zone_type == "lane":
        config["lane_zones"].append(
            {
                "name": lane_name,
                "polygon": clean_poly,
                "expected_vector": normalize_vector(expected_vector),
            }
        )
    else:
        raise ValueError(f"Unsupported zone_type: {zone_type!r}")

    config_path.parent.mkdir(parents=True, exist_ok=True)
    with config_path.open("w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2)
        fh.write("\n")

    return config


def load_first_frame(video_path: str) -> np.ndarray:
    """Read and return the first frame from a video path or camera index."""
    source: int | str = int(video_path) if video_path.isdigit() else video_path
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {video_path}")
    try:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to read first frame from: {video_path}")
        return frame
    finally:
        cap.release()


def _draw_canvas(
    base_frame: np.ndarray,
    config: Dict[str, Any],
    current_points: List[Tuple[int, int]],
    cursor_pos: Tuple[int, int] | None,
    status_msg: str,
) -> np.ndarray:
    canvas = base_frame.copy()

    for poly in config.get("no_parking_polygons", []):
        pts = np.array(poly, dtype=np.int32)
        if len(pts) >= 3:
            cv2.polylines(canvas, [pts], isClosed=True, color=(0, 0, 255), thickness=2)

    for lane in config.get("lane_zones", []):
        pts = np.array(lane.get("polygon", []), dtype=np.int32)
        if len(pts) >= 3:
            cv2.polylines(canvas, [pts], isClosed=True, color=(255, 200, 0), thickness=2)

    if current_points:
        for idx, pt in enumerate(current_points):
            cv2.circle(canvas, pt, 5, (0, 255, 0), -1)
            if idx > 0:
                cv2.line(canvas, current_points[idx - 1], pt, (0, 255, 0), 2)
        if cursor_pos is not None:
            cv2.line(canvas, current_points[-1], cursor_pos, (0, 255, 255), 1)
        if len(current_points) >= 3:
            cv2.line(canvas, current_points[-1], current_points[0], (0, 180, 0), 1)

    help_text = "L-Click: add vertex | R-Click / 's': save | 'u': undo | 'c': clear | 'q': quit"
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 52), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        help_text,
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    if status_msg:
        cv2.putText(
            canvas,
            status_msg,
            (10, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 180),
            1,
            cv2.LINE_AA,
        )
    return canvas


def run_calibration(
    video_path: str,
    config_path: Path,
    zone_type: str,
    lane_name: str,
    expected_vector: Sequence[float],
) -> None:
    """Launch the interactive OpenCV polygon calibration window."""
    first_frame = load_first_frame(video_path)
    config = load_zones_config(config_path)

    state: Dict[str, Any] = {
        "points": [],
        "cursor": None,
        "status": f"Mode: {zone_type} | Target: {config_path}",
        "saved_count": 0,
    }

    def _save_current() -> None:
        pts = state["points"]
        if len(pts) < 3:
            state["status"] = "Need at least 3 points before saving."
            return
        name = (
            lane_name
            if state["saved_count"] == 0
            else f"{lane_name}_{state['saved_count'] + 1}"
        )
        updated = save_polygon_to_config(
            config_path=config_path,
            polygon=[[x, y] for x, y in pts],
            zone_type=zone_type,
            lane_name=name,
            expected_vector=expected_vector,
        )
        config.clear()
        config.update(updated)
        state["points"] = []
        state["saved_count"] += 1
        state["status"] = f"Saved {zone_type} polygon #{state['saved_count']} to {config_path}"
        print(state["status"])

    def on_mouse(event: int, x: int, y: int, flags: int, param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            state["points"].append((x, y))
            state["status"] = f"Added vertex ({x}, {y}) [total: {len(state['points'])}]"
        elif event == cv2.EVENT_MOUSEMOVE:
            state["cursor"] = (x, y)
        elif event == cv2.EVENT_RBUTTONDOWN:
            _save_current()

    window_name = "RoadSentinel Vision - Zone Calibration"
    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window_name, on_mouse)
    except cv2.error as exc:
        raise RuntimeError(
            "OpenCV GUI windows are unavailable (opencv-python-headless is installed). "
            "Install 'opencv-python' instead of 'opencv-python-headless' to run "
            "interactive mouse calibration."
        ) from exc

    try:
        while True:
            canvas = _draw_canvas(
                first_frame,
                config,
                state["points"],
                state["cursor"],
                state["status"],
            )
            cv2.imshow(window_name, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("u"), 8) and state["points"]:
                removed = state["points"].pop()
                state["status"] = f"Removed vertex {removed}"
            elif key == ord("c"):
                state["points"] = []
                state["status"] = "Cleared active polygon vertices."
            elif key == ord("s"):
                _save_current()
    finally:
        cv2.destroyAllWindows()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive polygon zone calibration tool for RoadSentinel Vision."
    )
    parser.add_argument(
        "--video",
        required=True,
        help="Path to a video file or camera index whose first frame will be calibrated.",
    )
    parser.add_argument(
        "--config",
        default="config/zones.json",
        help="Path to zones JSON config file (default: config/zones.json).",
    )
    parser.add_argument(
        "--zone-type",
        choices=["no_parking", "lane"],
        default="no_parking",
        help="Type of polygon zone to calibrate (default: no_parking).",
    )
    parser.add_argument(
        "--name",
        default="lane_1",
        help="Lane name when --zone-type is 'lane' (default: lane_1).",
    )
    parser.add_argument(
        "--vector",
        nargs=2,
        type=float,
        default=[0.0, -1.0],
        metavar=("VX", "VY"),
        help="Expected traffic direction vector [vx, vy] for lane zones.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_calibration(
        video_path=args.video,
        config_path=Path(args.config),
        zone_type=args.zone_type,
        lane_name=args.name,
        expected_vector=args.vector,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
