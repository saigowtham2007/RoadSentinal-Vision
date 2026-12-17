"""Core detection, tracking, and traffic violation rule engine."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import queue
import threading
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from alpr.plate_recognizer import LicensePlateRecognizer
from storage.database import ViolationDatabase


DEFAULT_CLASS_ROLE_MAP: Dict[str, str] = {
    # Standard COCO weights
    "person": "rider",
    "car": "car",
    "motorcycle": "motorcycle",
    "motorbike": "motorcycle",
    "bus": "bus",
    "truck": "truck",
    # Custom fine-tuned weights
    "rider": "rider",
    "helmet": "helmet",
    "no_helmet": "no_helmet",
    "no-helmet": "no_helmet",
    "without_helmet": "no_helmet",
    "head": "head",
    "license_plate": "license_plate",
    "number_plate": "license_plate",
}

VEHICLE_ROLES = {"car", "motorcycle", "bus", "truck"}


def _box_center(box: Sequence[float]) -> Tuple[float, float]:
    return ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5)


def _bottom_center(box: Sequence[float]) -> Tuple[float, float]:
    return ((box[0] + box[2]) * 0.5, float(box[3]))


def _point_in_box(pt: Tuple[float, float], box: Sequence[float]) -> bool:
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


def _box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def render_roi_preview(
    frame: np.ndarray,
    config: Mapping[str, Any],
) -> np.ndarray:
    """Overlay translucent no-parking polygons and directional lane vectors on ``frame``."""
    canvas = frame.copy()
    overlay = frame.copy()

    for poly in config.get("no_parking_polygons", []):
        pts = np.array(poly, dtype=np.int32)
        if len(pts) < 3:
            continue
        cv2.fillPoly(overlay, [pts], color=(40, 40, 235))
        cv2.polylines(canvas, [pts], isClosed=True, color=(60, 60, 255), thickness=2)
        cv2.putText(
            canvas,
            "NO PARKING ZONE",
            (int(pts[0][0]), max(20, int(pts[0][1]) - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (90, 90, 255),
            2,
            cv2.LINE_AA,
        )

    for lane in config.get("lane_zones", []):
        pts = np.array(lane.get("polygon", []), dtype=np.int32)
        vec = lane.get("expected_vector", [0.0, -1.0])
        if len(pts) < 3:
            continue
        norm = math.hypot(float(vec[0]), float(vec[1])) or 1.0
        vx, vy = float(vec[0]) / norm, float(vec[1]) / norm
        cv2.fillPoly(overlay, [pts], color=(220, 170, 30))
        cv2.polylines(canvas, [pts], isClosed=True, color=(248, 189, 56), thickness=2)
        cx = int(np.mean(pts[:, 0]))
        cy = int(np.mean(pts[:, 1]))
        end_pt = (int(cx + vx * 45), int(cy + vy * 45))
        cv2.arrowedLine(canvas, (cx, cy), end_pt, (248, 189, 56), 3, tipLength=0.35)
        cv2.putText(
            canvas,
            str(lane.get("name", "lane")),
            (int(pts[0][0]), max(20, int(pts[0][1]) - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (248, 189, 56),
            2,
            cv2.LINE_AA,
        )

    return cv2.addWeighted(overlay, 0.24, canvas, 0.76, 0)


def _expanded_moto_boxes(
    moto_box: Sequence[float],
) -> Tuple[Tuple[float, float, float, float], Tuple[float, float, float, float]]:
    """Return (upper_expanded_box, full_expanded_box) for a motorcycle bbox."""
    x1, y1, x2, y2 = moto_box
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    exp_x1 = x1 - 0.25 * w
    exp_x2 = x2 + 0.25 * w
    exp_y1 = y1 - 0.45 * h
    upper_y2 = y1 + 0.65 * h
    full_y2 = y2 + 0.10 * h
    return (exp_x1, exp_y1, exp_x2, upper_y2), (exp_x1, exp_y1, exp_x2, full_y2)


class TrafficViolationDetector:
    """Multi-violation detector combining YOLO11 + ByteTrack with zone rules."""

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        config_path: str | Path = "config/zones.json",
        evidence_dir: str | Path = "outputs/evidence",
        tracker: str = "bytetrack.yaml",
        fps: float = 30.0,
        class_map: Optional[Mapping[str, str]] = None,
        plate_recognizer: Optional[LicensePlateRecognizer] = None,
        database: Optional[ViolationDatabase] = None,
        video_source: str = "",
        enable_async_alpr: bool = False,
    ) -> None:
        self.model_path = model_path
        self.model = YOLO(model_path)
        self.tracker = tracker
        self.fps = float(fps) if fps > 0 else 30.0
        self.evidence_dir = Path(evidence_dir)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.video_source = str(video_source)

        self.plate_recognizer = plate_recognizer
        self.database = database
        self.async_alpr_enabled = bool(
            enable_async_alpr or plate_recognizer is not None or database is not None
        )
        if self.async_alpr_enabled and self.plate_recognizer is None:
            self.plate_recognizer = LicensePlateRecognizer()

        self._alpr_queue: Optional[queue.Queue[Optional[Dict[str, Any]]]] = None
        self._alpr_thread: Optional[threading.Thread] = None
        self._vehicle_classes: Dict[int, str] = {}
        self._current_plate_boxes: List[Sequence[float]] = []

        if self.async_alpr_enabled:
            self._alpr_queue = queue.Queue()
            self._alpr_thread = threading.Thread(
                target=self._alpr_worker,
                name="RoadSentinelALPRWorker",
                daemon=True,
            )
            self._alpr_thread.start()

        self.class_role_map: Dict[str, str] = dict(DEFAULT_CLASS_ROLE_MAP)
        if class_map:
            for k, v in class_map.items():
                self.class_role_map[k.strip().lower()] = v.strip().lower()

        self.config = self._load_config(Path(config_path))
        thresholds = self.config.get("thresholds", {})
        self.parking_dwell_seconds = float(thresholds.get("parking_dwell_seconds", 15.0))
        self.wrong_side_cos_sim = float(thresholds.get("wrong_side_cos_sim", -0.5))
        self.min_frames_for_alert = int(thresholds.get("min_frames_for_alert", 5))
        self.conf_threshold = float(thresholds.get("conf_threshold", 0.4))

        self.no_parking_polygons: List[np.ndarray] = [
            np.array(poly, dtype=np.int32)
            for poly in self.config.get("no_parking_polygons", [])
            if len(poly) >= 3
        ]
        self.lane_zones: List[Dict[str, Any]] = []
        for lane in self.config.get("lane_zones", []):
            poly = lane.get("polygon", [])
            vec = lane.get("expected_vector", [0.0, -1.0])
            norm = math.hypot(float(vec[0]), float(vec[1]))
            if len(poly) >= 3 and norm > 1e-8:
                self.lane_zones.append(
                    {
                        "name": str(lane.get("name", "lane")),
                        "polygon": np.array(poly, dtype=np.int32),
                        "expected_vector": (float(vec[0]) / norm, float(vec[1]) / norm),
                    }
                )

        # Tracking and violation state
        self.track_history: Dict[int, Deque[Tuple[float, float]]] = {}
        self.dwell_timers: Dict[int, Dict[str, Any]] = {}
        self.frame_streaks: Dict[Tuple[int, str], int] = {}
        self.logged_violations: Dict[Tuple[int, str], Dict[str, Any]] = {}
        self.active_track_labels: Dict[int, set[str]] = {}
        self.frame_index: int = 0

        # Heuristic thresholds
        self.stationary_anchor_radius_px = 15.0
        self.heatmap_stationary_disp_px = 6.0
        self.min_wrong_side_disp_px = 8.0

        # Check whether the loaded model includes custom helmet/head classes
        model_names = getattr(self.model, "names", {}) or {}
        mapped_roles = {
            self.map_class_name(str(name))
            for name in (
                model_names.values()
                if isinstance(model_names, Mapping)
                else model_names
            )
        }
        self.supports_helmet_classes = bool(
            mapped_roles.intersection({"no_helmet", "helmet", "head"})
        )

    @staticmethod
    def _load_config(config_path: Path) -> Dict[str, Any]:
        if not config_path.exists():
            return {
                "no_parking_polygons": [],
                "lane_zones": [],
                "thresholds": {},
            }
        with config_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def map_class_name(self, raw_name: str) -> str:
        """Normalize raw model class names into canonical TrafficViolationDetector roles."""
        normalized = raw_name.strip().lower().replace(" ", "_")
        return self.class_role_map.get(normalized, normalized)

    def _get_raw_name(self, cls_id: int) -> str:
        names = getattr(self.model, "names", {})
        if isinstance(names, Mapping):
            return str(names.get(cls_id, cls_id))
        if isinstance(names, (list, tuple)) and 0 <= cls_id < len(names):
            return str(names[cls_id])
        return str(cls_id)

    @staticmethod
    def _crop_with_padding(
        clean_frame: np.ndarray,
        bbox: Sequence[float],
        pad: int = 16,
    ) -> np.ndarray:
        h, w = clean_frame.shape[:2]
        x1 = max(0, int(round(bbox[0])) - pad)
        y1 = max(0, int(round(bbox[1])) - pad)
        x2 = min(w, int(round(bbox[2])) + pad)
        y2 = min(h, int(round(bbox[3])) + pad)
        if x2 > x1 and y2 > y1:
            return clean_frame[y1:y2, x1:x2].copy()
        return clean_frame.copy()

    def _save_evidence(
        self,
        clean_frame: np.ndarray,
        bbox: Sequence[float],
        track_id: int,
        violation_type: str,
        frame_idx: int,
    ) -> Path:
        crop = self._crop_with_padding(clean_frame, bbox, pad=16)
        filename = f"{violation_type.lower()}_id{track_id}_f{frame_idx}.jpg"
        out_path = self.evidence_dir / filename
        cv2.imwrite(str(out_path), crop)
        return out_path

    def _alpr_worker(self) -> None:
        assert self._alpr_queue is not None
        while True:
            job = self._alpr_queue.get()
            if job is None:
                self._alpr_queue.task_done()
                break

            try:
                tid = int(job["track_id"])
                vtype = str(job["violation_type"])
                vclass = str(job["vehicle_class"])
                veh_crop: np.ndarray = job["vehicle_crop"]
                plate_crop: np.ndarray = job["plate_crop"]

                veh_path = self.evidence_dir / f"veh_{tid}_{vtype}.jpg"
                plate_path = self.evidence_dir / f"plate_{tid}_{vtype}.jpg"
                raw_plate_path = self.evidence_dir / f"raw_plate_{tid}_{vtype}.jpg"

                cv2.imwrite(str(veh_path), veh_crop)
                cv2.imwrite(str(raw_plate_path), plate_crop)

                plate_number = "UNREADABLE"
                ocr_conf = 0.0
                is_valid = False
                if self.plate_recognizer is not None:
                    preprocessed = self.plate_recognizer.preprocess_plate(plate_crop)
                    cv2.imwrite(str(plate_path), preprocessed)
                    plate_number, ocr_conf, is_valid = self.plate_recognizer.recognize(
                        plate_crop,
                        preprocessed=preprocessed,
                    )
                else:
                    cv2.imwrite(str(plate_path), plate_crop)

                if self.database is not None:
                    self.database.insert_violation(
                        track_id=tid,
                        violation_type=vtype,
                        vehicle_class=vclass,
                        vehicle_image_path=str(veh_path),
                        plate_image_path=str(plate_path),
                        video_source=str(job["video_source"]),
                        plate_number=plate_number,
                        ocr_confidence=ocr_conf,
                        plate_valid_format=is_valid,
                        timestamp=str(job["timestamp"]),
                    )

                key = (tid, vtype)
                if key in self.logged_violations:
                    self.logged_violations[key].update(
                        {
                            "plate_number": plate_number,
                            "ocr_confidence": ocr_conf,
                            "plate_valid_format": is_valid,
                            "vehicle_image_path": str(veh_path),
                            "plate_image_path": str(plate_path),
                            "raw_plate_image_path": str(raw_plate_path),
                        }
                    )
            except Exception as exc:
                print(f"[ALPR Worker Error] track={job.get('track_id')}: {exc}")
            finally:
                self._alpr_queue.task_done()

    def shutdown(self) -> None:
        """Drain any pending async ALPR jobs and stop the background worker thread."""
        if self._alpr_queue is None:
            return
        self._alpr_queue.join()
        self._alpr_queue.put(None)
        if self._alpr_thread is not None and self._alpr_thread.is_alive():
            self._alpr_thread.join(timeout=5.0)
        self._alpr_queue = None
        self._alpr_thread = None

    def _trigger_violation(
        self,
        clean_frame: np.ndarray,
        track_id: int,
        violation_type: str,
        bbox: Sequence[float],
        frame_idx: int,
        timestamp_sec: float,
        details: str = "",
        vehicle_class: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        self.active_track_labels.setdefault(track_id, set()).add(violation_type)
        key = (track_id, violation_type)
        if key in self.logged_violations:
            return None

        resolved_class = vehicle_class or self._vehicle_classes.get(track_id, "vehicle")

        if self._alpr_queue is not None:
            veh_path = self.evidence_dir / f"veh_{track_id}_{violation_type}.jpg"
            plate_path = self.evidence_dir / f"plate_{track_id}_{violation_type}.jpg"
            veh_crop = self._crop_with_padding(clean_frame, bbox, pad=16)

            plate_crop: Optional[np.ndarray] = None
            if self.plate_recognizer is not None:
                plate_crop = self.plate_recognizer.get_best_crop(track_id)
                if plate_crop is None:
                    plate_crop = self.plate_recognizer.extract_plate_crop(
                        clean_frame,
                        bbox,
                        self._current_plate_boxes,
                    )
            else:
                plate_crop = veh_crop

            record = {
                "track_id": track_id,
                "violation_type": violation_type,
                "vehicle_class": resolved_class,
                "frame_idx": frame_idx,
                "timestamp_sec": round(timestamp_sec, 2),
                "evidence_path": str(veh_path),
                "vehicle_image_path": str(veh_path),
                "plate_image_path": str(plate_path),
                "details": details,
            }
            self.logged_violations[key] = record
            self._alpr_queue.put(
                {
                    "track_id": track_id,
                    "violation_type": violation_type,
                    "vehicle_class": resolved_class,
                    "vehicle_crop": veh_crop,
                    "plate_crop": plate_crop,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "video_source": self.video_source,
                }
            )
            return record

        evidence_path = self._save_evidence(
            clean_frame=clean_frame,
            bbox=bbox,
            track_id=track_id,
            violation_type=violation_type,
            frame_idx=frame_idx,
        )
        record = {
            "track_id": track_id,
            "violation_type": violation_type,
            "vehicle_class": resolved_class,
            "frame_idx": frame_idx,
            "timestamp_sec": round(timestamp_sec, 2),
            "evidence_path": str(evidence_path),
            "details": details,
        }
        self.logged_violations[key] = record
        return record

    def _extract_detections(self, result: Any) -> List[Dict[str, Any]]:
        detections: List[Dict[str, Any]] = []
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)
        id_arr = (
            boxes.id.cpu().numpy().astype(int)
            if boxes.id is not None
            else np.full(len(xyxy_arr), -1, dtype=int)
        )

        for idx in range(len(xyxy_arr)):
            raw_name = self._get_raw_name(int(cls_arr[idx]))
            role = self.map_class_name(raw_name)
            detections.append(
                {
                    "track_id": int(id_arr[idx]),
                    "role": role,
                    "raw_name": raw_name,
                    "conf": float(conf_arr[idx]),
                    "bbox": [float(v) for v in xyxy_arr[idx]],
                }
            )
        return detections

    def _is_vehicle_stationary(self, track_id: int) -> bool:
        if track_id < 0:
            return False
        history = self.track_history.get(track_id)
        if not history or len(history) < 5:
            return False
        p_old = history[-5]
        p_now = history[-1]
        return math.hypot(p_now[0] - p_old[0], p_now[1] - p_old[1]) < self.heatmap_stationary_disp_px

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp_sec: Optional[float] = None,
        frame_idx: Optional[int] = None,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Run tracking and violation rules on one BGR frame.

        Returns:
            annotated_frame: Frame with ROI polygons, boxes, IDs, and alerts drawn.
            heatmap_vehicles: List of ``{"bbox": ..., "is_stationary": bool}`` dicts.
            new_violations: List of newly logged violation event dicts for this frame.
        """
        if frame_idx is None:
            frame_idx = self.frame_index
        self.frame_index = frame_idx + 1

        if timestamp_sec is None:
            timestamp_sec = frame_idx / self.fps

        clean_frame = frame.copy()
        results = self.model.track(
            frame,
            persist=True,
            tracker=self.tracker,
            conf=self.conf_threshold,
            verbose=False,
        )
        detections = self._extract_detections(results[0]) if results else []

        # Group detections by canonical role
        vehicles = [d for d in detections if d["role"] in VEHICLE_ROLES]
        motorcycles = [d for d in vehicles if d["role"] == "motorcycle"]
        riders = [d for d in detections if d["role"] in {"rider", "head"}]
        helmets = [d for d in detections if d["role"] == "helmet"]
        no_helmets = [d for d in detections if d["role"] == "no_helmet"]
        heads = [d for d in detections if d["role"] == "head"]
        plate_boxes = [d["bbox"] for d in detections if d["role"] == "license_plate"]
        self._current_plate_boxes = plate_boxes

        new_violations: List[Dict[str, Any]] = []
        heatmap_vehicles: List[Dict[str, Any]] = []

        # 1. Update track history & evaluate vehicle rules (Wrong-Side & Illegal Parking)
        for veh in vehicles:
            tid = veh["track_id"]
            bbox = veh["bbox"]
            anchor = _bottom_center(bbox)

            if tid >= 0:
                hist = self.track_history.setdefault(tid, deque(maxlen=60))
                hist.append(anchor)
                self._vehicle_classes[tid] = veh["role"]
                if self.plate_recognizer is not None:
                    candidate_plate = self.plate_recognizer.extract_plate_crop(
                        clean_frame,
                        bbox,
                        plate_boxes,
                    )
                    self.plate_recognizer.update_best_crop(tid, candidate_plate)

            is_stationary = self._is_vehicle_stationary(tid)
            heatmap_vehicles.append({"bbox": bbox, "is_stationary": is_stationary})

            if tid < 0:
                continue

            # Rule: Wrong-Side Driving (15-frame displacement vector inside lane_zone)
            hist = self.track_history[tid]
            matched_lane = None
            for lane in self.lane_zones:
                if cv2.pointPolygonTest(lane["polygon"], anchor, False) >= 0:
                    matched_lane = lane
                    break

            wrong_side_key = (tid, "WRONG_SIDE")
            if matched_lane is not None and len(hist) >= 16:
                p_old = hist[-16]
                p_now = hist[-1]
                dx = p_now[0] - p_old[0]
                dy = p_now[1] - p_old[1]
                disp = math.hypot(dx, dy)
                if disp >= self.min_wrong_side_disp_px:
                    vx, vy = matched_lane["expected_vector"]
                    cos_sim = (dx * vx + dy * vy) / disp
                    if cos_sim < self.wrong_side_cos_sim:
                        self.frame_streaks[wrong_side_key] = (
                            self.frame_streaks.get(wrong_side_key, 0) + 1
                        )
                        evt = self._trigger_violation(
                            clean_frame=clean_frame,
                            track_id=tid,
                            violation_type="WRONG_SIDE",
                            bbox=bbox,
                            frame_idx=frame_idx,
                            timestamp_sec=timestamp_sec,
                            details=f"{matched_lane['name']} cos_sim={cos_sim:.2f}",
                        )
                        if evt:
                            new_violations.append(evt)
                    else:
                        self.frame_streaks[wrong_side_key] = 0
                else:
                    self.frame_streaks[wrong_side_key] = 0
            else:
                self.frame_streaks[wrong_side_key] = 0

            # Rule: Illegal On-Street Parking (bottom-center inside no_parking_polygons)
            in_no_parking = any(
                cv2.pointPolygonTest(poly, anchor, False) >= 0
                for poly in self.no_parking_polygons
            )
            if in_no_parking:
                dwell = self.dwell_timers.get(tid)
                if dwell is None:
                    self.dwell_timers[tid] = {
                        "start_time": timestamp_sec,
                        "anchor": anchor,
                        "elapsed": 0.0,
                    }
                else:
                    moved = math.hypot(
                        anchor[0] - dwell["anchor"][0],
                        anchor[1] - dwell["anchor"][1],
                    )
                    if moved <= self.stationary_anchor_radius_px:
                        dwell["elapsed"] = timestamp_sec - dwell["start_time"]
                    else:
                        dwell["start_time"] = timestamp_sec
                        dwell["anchor"] = anchor
                        dwell["elapsed"] = 0.0

                if self.dwell_timers[tid]["elapsed"] >= self.parking_dwell_seconds:
                    evt = self._trigger_violation(
                        clean_frame=clean_frame,
                        track_id=tid,
                        violation_type="ILLEGAL_PARKING",
                        bbox=bbox,
                        frame_idx=frame_idx,
                        timestamp_sec=timestamp_sec,
                        details=f"dwell={self.dwell_timers[tid]['elapsed']:.1f}s",
                    )
                    if evt:
                        new_violations.append(evt)
            else:
                self.dwell_timers.pop(tid, None)

        # 2. Evaluate Motorcycle Rules (Helmet Non-Compliance & Triple Riding)
        unhelmeted_boxes: List[Sequence[float]] = [d["bbox"] for d in no_helmets]
        for head in heads:
            h_box = head["bbox"]
            h_center = _box_center(h_box)
            covered_by_helmet = any(
                _box_iou(h_box, hel["bbox"]) > 0.25 or _point_in_box(h_center, hel["bbox"])
                for hel in helmets
            )
            if not covered_by_helmet:
                unhelmeted_boxes.append(h_box)

        for moto in motorcycles:
            mid = moto["track_id"]
            if mid < 0:
                continue
            upper_box, full_exp_box = _expanded_moto_boxes(moto["bbox"])

            # Helmet Non-Compliance
            helmet_key = (mid, "NO_HELMET")
            has_no_helmet = any(
                _point_in_box(_box_center(box), upper_box) for box in unhelmeted_boxes
            )
            if has_no_helmet:
                self.frame_streaks[helmet_key] = self.frame_streaks.get(helmet_key, 0) + 1
                if self.frame_streaks[helmet_key] >= self.min_frames_for_alert:
                    evt = self._trigger_violation(
                        clean_frame=clean_frame,
                        track_id=mid,
                        violation_type="NO_HELMET",
                        bbox=moto["bbox"],
                        frame_idx=frame_idx,
                        timestamp_sec=timestamp_sec,
                        details=f"streak={self.frame_streaks[helmet_key]}",
                    )
                    if evt:
                        new_violations.append(evt)
            else:
                self.frame_streaks[helmet_key] = 0

            # Triple Riding (>= 3 riders/heads associated with one motorcycle track_id)
            triple_key = (mid, "TRIPLE_RIDING")
            associated_riders = sum(
                1 for r in riders if _point_in_box(_box_center(r["bbox"]), full_exp_box)
            )
            if associated_riders >= 3:
                self.frame_streaks[triple_key] = self.frame_streaks.get(triple_key, 0) + 1
                if self.frame_streaks[triple_key] >= self.min_frames_for_alert:
                    evt = self._trigger_violation(
                        clean_frame=clean_frame,
                        track_id=mid,
                        violation_type="TRIPLE_RIDING",
                        bbox=moto["bbox"],
                        frame_idx=frame_idx,
                        timestamp_sec=timestamp_sec,
                        details=f"riders={associated_riders}",
                    )
                    if evt:
                        new_violations.append(evt)
            else:
                self.frame_streaks[triple_key] = 0

        annotated = self._draw_annotations(clean_frame, detections)
        return annotated, heatmap_vehicles, new_violations

    def _draw_annotations(
        self,
        frame: np.ndarray,
        detections: List[Dict[str, Any]],
    ) -> np.ndarray:
        annotated = frame.copy()

        # Draw No-Parking polygons
        for poly in self.no_parking_polygons:
            cv2.polylines(annotated, [poly], isClosed=True, color=(0, 0, 255), thickness=2)
            x, y = int(poly[0][0]), max(18, int(poly[0][1]) - 6)
            cv2.putText(
                annotated,
                "NO PARKING",
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        # Draw Lane zones + expected direction vector
        for lane in self.lane_zones:
            poly = lane["polygon"]
            cv2.polylines(annotated, [poly], isClosed=True, color=(255, 200, 0), thickness=2)
            cx = int(np.mean(poly[:, 0]))
            cy = int(np.mean(poly[:, 1]))
            vx, vy = lane["expected_vector"]
            end_pt = (int(cx + vx * 35), int(cy + vy * 35))
            cv2.arrowedLine(annotated, (cx, cy), end_pt, (255, 200, 0), 2, tipLength=0.35)
            cv2.putText(
                annotated,
                lane["name"],
                (int(poly[0][0]), max(18, int(poly[0][1]) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 200, 0),
                2,
                cv2.LINE_AA,
            )

        # Draw detections, track IDs, and violation labels
        for det in detections:
            tid = det["track_id"]
            role = det["role"]
            x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
            labels = sorted(self.active_track_labels.get(tid, set())) if tid >= 0 else []

            if labels:
                color = (0, 0, 255)
            elif role in VEHICLE_ROLES:
                color = (0, 220, 0)
            elif role == "no_helmet":
                color = (0, 140, 255)
            else:
                color = (220, 180, 0)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            id_str = f"#{tid}" if tid >= 0 else "#-"
            tag = f"{id_str} {role} {det['conf']:.2f}"
            dwell = self.dwell_timers.get(tid)
            if dwell and dwell["elapsed"] > 0.5:
                tag += f" [{dwell['elapsed']:.1f}s]"

            cv2.putText(
                annotated,
                tag,
                (x1, max(15, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                cv2.LINE_AA,
            )

            if labels:
                v_text = " | ".join(labels)
                cv2.putText(
                    annotated,
                    v_text,
                    (x1, min(annotated.shape[0] - 8, y2 + 18)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

        return annotated
