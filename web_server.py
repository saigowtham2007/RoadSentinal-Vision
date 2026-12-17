"""FastAPI web server and REST API for RoadSentinel Vision."""

from __future__ import annotations

from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional
import zipfile

import cv2
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from alpr.plate_recognizer import LicensePlateRecognizer, validate_indian_plate
from dashboard.challan_generator import FINE_SCHEDULE, generate_challan_pdf
from detector.heatmap import CongestionHeatmap
from detector.violation_engine import TrafficViolationDetector, render_roi_preview
from security_utils import (
    safe_resolve_evidence_path,
    safe_resolve_path,
    validate_and_save_video_upload,
)
from storage.database import ViolationDatabase


BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"
MODEL_PATH = os.getenv("ROADSENTINEL_MODEL_PATH", str(BASE_DIR / "yolo11n.pt"))
CONFIG_PATH = Path(os.getenv("ROADSENTINEL_CONFIG_PATH", str(BASE_DIR / "config" / "zones.json")))
DB_PATH = Path(os.getenv("ROADSENTINEL_DB_PATH", str(BASE_DIR / "outputs" / "violations.db")))
EVIDENCE_DIR = Path(os.getenv("ROADSENTINEL_EVIDENCE_DIR", str(BASE_DIR / "outputs" / "evidence")))
SAMPLE_DIR = Path(os.getenv("ROADSENTINEL_SAMPLE_DIR", str(BASE_DIR / "data" / "sample_videos")))
ANNOTATED_VIDEO_PATH = BASE_DIR / "outputs" / "annotated_phase2.mp4"
HEATMAP_IMAGE_PATH = BASE_DIR / "outputs" / "latest_heatmap.jpg"
HEATMAP_GRID_PATH = BASE_DIR / "outputs" / "latest_heatmap.npy"
REFERENCE_FRAME_PATH = BASE_DIR / "outputs" / "latest_reference_frame.jpg"

COLORMAP_OPTIONS: Dict[str, int] = {
    "JET": cv2.COLORMAP_JET,
    "INFERNO": cv2.COLORMAP_INFERNO,
    "TURBO": cv2.COLORMAP_TURBO,
}

app = FastAPI(
    title="RoadSentinel Vision API",
    description="Multi-Violation Computer Vision & Kerbside Flow Telemetry",
    version="4.0.0",
)

if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

_state_lock = threading.RLock()
_recognizer_lock = threading.Lock()
_recognizer_instance: Optional[LicensePlateRecognizer] = None

_analysis_state: Dict[str, Any] = {
    "running": False,
    "video_name": "",
    "frame_idx": 0,
    "total_frames": 0,
    "progress": 0.0,
    "fps": 0.0,
    "active_vehicles": 0,
    "live_violations": 0,
    "latest_violation": None,
    "error": None,
    "completed_at": None,
}


class ConfigUpdateRequest(BaseModel):
    conf_threshold: float = Field(ge=0.10, le=0.95)
    parking_dwell_seconds: float = Field(ge=1.0, le=60.0)


class AnalyzeRequest(BaseModel):
    video: str = Field(min_length=1)
    conf_threshold: Optional[float] = Field(default=None, ge=0.10, le=0.95)
    parking_dwell_seconds: Optional[float] = Field(default=None, ge=1.0, le=60.0)


class VerifyPlateRequest(BaseModel):
    plate_number: str = Field(min_length=1, max_length=32)


def _get_recognizer() -> LicensePlateRecognizer:
    global _recognizer_instance
    with _recognizer_lock:
        if _recognizer_instance is None:
            _recognizer_instance = LicensePlateRecognizer()
        return _recognizer_instance


def _load_zones_config() -> Dict[str, Any]:
    if not CONFIG_PATH.exists():
        return {
            "no_parking_polygons": [],
            "lane_zones": [],
            "thresholds": {
                "parking_dwell_seconds": 15.0,
                "wrong_side_cos_sim": -0.5,
                "min_frames_for_alert": 5,
                "conf_threshold": 0.4,
            },
        }
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _save_thresholds(conf_threshold: float, parking_dwell_seconds: float) -> Dict[str, Any]:
    cfg = _load_zones_config()
    thresholds = cfg.setdefault("thresholds", {})
    thresholds["conf_threshold"] = round(float(conf_threshold), 2)
    thresholds["parking_dwell_seconds"] = round(float(parking_dwell_seconds), 1)
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CONFIG_PATH.open("w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)
        fh.write("\n")
    return cfg


def _list_sample_videos() -> List[str]:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    exts = {".mp4", ".avi", ".mov", ".mkv"}
    return sorted(
        p.name for p in SAMPLE_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts
    )


def _get_preview_frame(video_name: Optional[str]) -> np.ndarray:
    if video_name:
        try:
            safe_video = safe_resolve_path(SAMPLE_DIR, video_name)
            if safe_video.is_file():
                cap = cv2.VideoCapture(str(safe_video))
                try:
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        return frame
                finally:
                    cap.release()
        except ValueError:
            pass

    if REFERENCE_FRAME_PATH.is_file():
        ref = cv2.imread(str(REFERENCE_FRAME_PATH))
        if ref is not None:
            return ref

    canvas = np.full((480, 640, 3), 236, dtype=np.uint8)
    cv2.rectangle(canvas, (35, 80), (625, 470), (214, 208, 198), -1)
    cv2.line(canvas, (270, 80), (270, 470), (140, 148, 160), 2)
    cv2.line(canvas, (455, 80), (455, 470), (136, 148, 13), 2)
    cv2.putText(
        canvas,
        "REFERENCE ROADWAY CANVAS (640x480)",
        (165, 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (60, 72, 88),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _run_analysis_worker(video_path: Path) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        with _state_lock:
            _analysis_state["running"] = False
            _analysis_state["error"] = f"Unable to open video: {video_path.name}"
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    ANNOTATED_VIDEO_PATH.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(ANNOTATED_VIDEO_PATH),
        cv2.VideoWriter_fourcc(*"avc1"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        writer = cv2.VideoWriter(
            str(ANNOTATED_VIDEO_PATH),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
    if not writer.isOpened():
        cap.release()
        with _state_lock:
            _analysis_state["running"] = False
            _analysis_state["error"] = "Failed to initialize video writer."
        return

    with _state_lock:
        _analysis_state.update(
            {
                "running": True,
                "video_name": video_path.name,
                "frame_idx": 0,
                "total_frames": total_frames,
                "progress": 0.0,
                "fps": 0.0,
                "active_vehicles": 0,
                "live_violations": 0,
                "latest_violation": None,
                "error": None,
                "completed_at": None,
            }
        )

    db = ViolationDatabase(DB_PATH)
    detector: Optional[TrafficViolationDetector] = None
    heatmap = CongestionHeatmap(frame_shape=(height, width))
    frame_idx = 0
    live_violations = 0
    last_frame: Optional[np.ndarray] = None
    t_start = time.monotonic()

    try:
        recognizer = _get_recognizer()
        detector = TrafficViolationDetector(
            model_path=MODEL_PATH,
            config_path=CONFIG_PATH,
            evidence_dir=EVIDENCE_DIR,
            fps=fps,
            plate_recognizer=recognizer,
            database=db,
            video_source=video_path.name,
            enable_async_alpr=True,
        )

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            last_frame = frame
            annotated, vehicles, new_violations = detector.process_frame(
                frame,
                timestamp_sec=frame_idx / fps,
                frame_idx=frame_idx,
            )
            heatmap.update(frame.shape, vehicles)
            blended = heatmap.render_overlay(annotated, alpha=0.45)
            writer.write(blended)

            frame_idx += 1
            elapsed = max(1e-3, time.monotonic() - t_start)
            proc_fps = round(frame_idx / elapsed, 2)
            progress = min(1.0, frame_idx / total_frames) if total_frames > 0 else 0.5

            with _state_lock:
                _analysis_state["frame_idx"] = frame_idx
                _analysis_state["progress"] = round(progress, 4)
                _analysis_state["fps"] = proc_fps
                _analysis_state["active_vehicles"] = len(vehicles)
                if new_violations:
                    live_violations += len(new_violations)
                    _analysis_state["live_violations"] = live_violations
                    last_evt = new_violations[-1]
                    _analysis_state["latest_violation"] = {
                        "track_id": last_evt.get("track_id"),
                        "violation_type": last_evt.get("violation_type"),
                        "vehicle_class": last_evt.get("vehicle_class"),
                    }
    except Exception as exc:
        with _state_lock:
            _analysis_state["error"] = str(exc)
    finally:
        cap.release()
        writer.release()
        if detector is not None:
            detector.shutdown()

        HEATMAP_IMAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
        base = (
            last_frame
            if last_frame is not None
            else np.zeros((height, width, 3), dtype=np.uint8)
        )
        cv2.imwrite(str(REFERENCE_FRAME_PATH), base)
        cv2.imwrite(str(HEATMAP_IMAGE_PATH), heatmap.render_overlay(base, alpha=0.45))
        if heatmap.grid is not None:
            np.save(str(HEATMAP_GRID_PATH), heatmap.grid)

        db.close()
        with _state_lock:
            _analysis_state["running"] = False
            _analysis_state["progress"] = 1.0 if _analysis_state["error"] is None else _analysis_state["progress"]
            _analysis_state["completed_at"] = datetime.now(timezone.utc).isoformat()


@app.get("/")
def serve_index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Frontend entrypoint not found.")
    return FileResponse(str(index_path))


@app.get("/api/config")
def get_config() -> Dict[str, Any]:
    cfg = _load_zones_config()
    return {
        "thresholds": cfg.get("thresholds", {}),
        "no_parking_count": len(cfg.get("no_parking_polygons", [])),
        "lane_zones": [
            {
                "name": str(l.get("name", "lane")),
                "expected_vector": l.get("expected_vector", [0.0, -1.0]),
            }
            for l in cfg.get("lane_zones", [])
        ],
        "sample_videos": _list_sample_videos(),
    }


@app.post("/api/config")
def update_config(payload: ConfigUpdateRequest) -> Dict[str, Any]:
    cfg = _save_thresholds(payload.conf_threshold, payload.parking_dwell_seconds)
    return {"status": "updated", "thresholds": cfg.get("thresholds", {})}


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)) -> Dict[str, str]:
    try:
        content = await file.read()
        fake_stream = type(
            "_MemUpload",
            (),
            {"name": file.filename or "", "getbuffer": lambda self: memoryview(content)},
        )()
        saved_path = validate_and_save_video_upload(fake_stream, SAMPLE_DIR)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await file.close()

    return {
        "filename": saved_path.name,
        "message": f"Validated & saved securely as {saved_path.name}",
    }


@app.get("/api/roi-preview")
def get_roi_preview(video: Optional[str] = Query(default=None)) -> Response:
    cfg = _load_zones_config()
    base = _get_preview_frame(video)
    roi_img = render_roi_preview(base, cfg)
    ok, encoded = cv2.imencode(".jpg", roi_img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode ROI preview image.")
    return Response(content=encoded.tobytes(), media_type="image/jpeg")


@app.post("/api/analyze")
def start_analysis(payload: AnalyzeRequest) -> Dict[str, Any]:
    with _state_lock:
        if _analysis_state["running"]:
            raise HTTPException(status_code=409, detail="Analysis is already running.")

    try:
        safe_video = safe_resolve_path(SAMPLE_DIR, payload.video)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not safe_video.is_file():
        raise HTTPException(status_code=404, detail=f"Video not found: {safe_video.name}")

    if payload.conf_threshold is not None and payload.parking_dwell_seconds is not None:
        _save_thresholds(payload.conf_threshold, payload.parking_dwell_seconds)

    worker = threading.Thread(
        target=_run_analysis_worker,
        args=(safe_video,),
        name="RoadSentinelAnalyzeThread",
        daemon=True,
    )
    worker.start()
    return {"status": "started", "video": safe_video.name}


@app.get("/api/status")
def get_status() -> Dict[str, Any]:
    with _state_lock:
        snapshot = dict(_analysis_state)
    snapshot["has_annotated_video"] = (
        ANNOTATED_VIDEO_PATH.is_file() and ANNOTATED_VIDEO_PATH.stat().st_size > 0
    )
    snapshot["has_heatmap"] = (
        (HEATMAP_GRID_PATH.is_file() and REFERENCE_FRAME_PATH.is_file())
        or HEATMAP_IMAGE_PATH.is_file()
    )
    return snapshot


@app.get("/api/video")
def get_annotated_video() -> FileResponse:
    if not ANNOTATED_VIDEO_PATH.is_file() or ANNOTATED_VIDEO_PATH.stat().st_size == 0:
        raise HTTPException(status_code=404, detail="Annotated video not generated yet.")
    return FileResponse(str(ANNOTATED_VIDEO_PATH), media_type="video/mp4")


@app.get("/api/heatmap")
def get_heatmap(
    alpha: float = Query(default=0.45, ge=0.0, le=1.0),
    colormap: str = Query(default="JET"),
) -> Response:
    cmap = COLORMAP_OPTIONS.get(colormap.upper(), cv2.COLORMAP_JET)
    rendered: Optional[np.ndarray] = None

    if HEATMAP_GRID_PATH.is_file() and REFERENCE_FRAME_PATH.is_file():
        grid = np.load(str(HEATMAP_GRID_PATH))
        ref = cv2.imread(str(REFERENCE_FRAME_PATH))
        if ref is not None and grid.ndim == 2:
            hm = CongestionHeatmap(frame_shape=ref.shape[:2])
            hm.grid = grid.astype(np.float32)
            rendered = hm.render_overlay(ref, alpha=alpha, colormap=cmap)
    elif HEATMAP_IMAGE_PATH.is_file():
        heat_img = cv2.imread(str(HEATMAP_IMAGE_PATH))
        if heat_img is not None:
            if REFERENCE_FRAME_PATH.is_file():
                ref = cv2.imread(str(REFERENCE_FRAME_PATH))
                if ref is not None and ref.shape == heat_img.shape:
                    gray = cv2.cvtColor(heat_img, cv2.COLOR_BGR2GRAY)
                    recolored = cv2.applyColorMap(gray, cmap)
                    rendered = cv2.addWeighted(ref, 1.0 - alpha, recolored, alpha, 0)
            if rendered is None:
                rendered = heat_img

    if rendered is None:
        raise HTTPException(status_code=404, detail="No congestion heatmap generated yet.")

    ok, encoded = cv2.imencode(".jpg", rendered, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode heatmap JPEG.")
    return Response(content=encoded.tobytes(), media_type="image/jpeg")


@app.get("/api/violations")
def list_violations(
    violation_type: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    limit: int = Query(default=500, ge=1, le=2000),
) -> Dict[str, Any]:
    db = ViolationDatabase(DB_PATH)
    try:
        stats = db.get_summary_stats()
        active_type = (
            None
            if not violation_type or violation_type.upper() == "ALL"
            else violation_type.upper()
        )
        records = db.get_all_violations(violation_type=active_type, limit=limit)
    finally:
        db.close()

    if search:
        q = search.strip().lower().lstrip("#")
        if q:
            records = [
                r
                for r in records
                if q in str(r.get("plate_number", "")).lower()
                or q in str(r.get("track_id", "")).lower()
                or q in str(r.get("video_source", "")).lower()
                or q in str(r.get("violation_type", "")).lower()
            ]

    enriched: List[Dict[str, Any]] = []
    for r in records:
        rec = dict(r)
        rec["fine_amount"] = FINE_SCHEDULE.get(str(rec["violation_type"]).upper(), "INR 1,000")
        enriched.append(rec)

    return {
        "stats": stats,
        "total": sum(stats.values()),
        "violations": enriched,
    }


@app.get("/api/evidence/{kind}/{violation_id}")
def get_evidence_image(kind: str, violation_id: int) -> Response:
    if kind not in {"vehicle", "plate", "raw_plate"}:
        raise HTTPException(status_code=400, detail="Invalid evidence image kind.")

    db = ViolationDatabase(DB_PATH)
    try:
        rows = db.get_all_violations(limit=1000)
    finally:
        db.close()

    record = next((r for r in rows if int(r["id"]) == int(violation_id)), None)
    if record is None:
        raise HTTPException(status_code=404, detail="Violation record not found.")

    if kind == "vehicle":
        raw_path = str(record.get("vehicle_image_path", "")).strip()
    elif kind == "plate":
        raw_path = str(record.get("plate_image_path", "")).strip()
    else:
        raw_name = f"raw_plate_{record['track_id']}_{record['violation_type']}.jpg"
        raw_path = str(EVIDENCE_DIR / raw_name)

    if raw_path:
        try:
            resolved = safe_resolve_evidence_path(raw_path, base_dir=EVIDENCE_DIR)
            if resolved.is_file():
                return Response(content=resolved.read_bytes(), media_type="image/jpeg")
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    # Smart lower-center fallback if raw_plate_<id>_<type>.jpg was absent
    if kind == "raw_plate":
        veh_str = str(record.get("vehicle_image_path", "")).strip()
        if veh_str:
            try:
                veh_resolved = safe_resolve_evidence_path(veh_str, base_dir=EVIDENCE_DIR)
                if veh_resolved.is_file():
                    img = cv2.imread(str(veh_resolved))
                    if img is not None and img.size > 0:
                        h, w = img.shape[:2]
                        crop = LicensePlateRecognizer.extract_plate_crop(img, [0, 0, w, h])
                        ok, enc = cv2.imencode(".jpg", crop)
                        if ok:
                            return Response(content=enc.tobytes(), media_type="image/jpeg")
            except ValueError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc

    raise HTTPException(status_code=404, detail="Evidence image unavailable.")


@app.patch("/api/violations/{violation_id}/verify")
def verify_plate(violation_id: int, payload: VerifyPlateRequest) -> Dict[str, Any]:
    clean_plate = payload.plate_number.strip().upper()
    is_valid = validate_indian_plate(clean_plate) or bool(clean_plate)

    db = ViolationDatabase(DB_PATH)
    try:
        rows = db.get_all_violations(limit=1000)
        exists = any(int(r["id"]) == int(violation_id) for r in rows)
        if not exists:
            raise HTTPException(status_code=404, detail="Violation record not found.")
        db.update_plate_verification(violation_id, clean_plate, plate_valid_format=is_valid)
    finally:
        db.close()

    return {
        "id": violation_id,
        "plate_number": clean_plate,
        "plate_valid_format": is_valid,
    }


@app.get("/api/violations/{violation_id}/challan")
def download_challan(violation_id: int) -> Response:
    db = ViolationDatabase(DB_PATH)
    try:
        rows = db.get_all_violations(limit=1000)
    finally:
        db.close()

    record = next((r for r in rows if int(r["id"]) == int(violation_id)), None)
    if record is None:
        raise HTTPException(status_code=404, detail="Violation record not found.")

    pdf_bytes = generate_challan_pdf(record, allowed_base_dir=EVIDENCE_DIR)
    vtype = str(record.get("violation_type", "VIOLATION")).upper()
    filename = f"challan_RS_{int(violation_id):06d}_{vtype}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/shift-report")
def download_shift_report() -> Response:
    db = ViolationDatabase(DB_PATH)
    try:
        records = db.get_all_violations(limit=1000)
    finally:
        db.close()

    buf = io.BytesIO()
    df = pd.DataFrame(records)
    csv_bytes = (
        df.to_csv(index=False).encode("utf-8")
        if not df.empty
        else b"id,timestamp,track_id,violation_type,vehicle_class,plate_number,ocr_confidence\n"
    )
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("violations_shift_report.csv", csv_bytes)
        if HEATMAP_IMAGE_PATH.is_file():
            zf.write(HEATMAP_IMAGE_PATH, arcname="latest_heatmap.jpg")
        added: set[str] = set()
        for rec in records:
            for key in ("vehicle_image_path", "plate_image_path"):
                raw_p = str(rec.get(key, "")).strip()
                if not raw_p:
                    continue
                try:
                    resolved = safe_resolve_evidence_path(raw_p, base_dir=EVIDENCE_DIR)
                except ValueError:
                    continue
                if resolved.is_file() and resolved.name not in added:
                    zf.write(resolved, arcname=f"evidence/{resolved.name}")
                    added.add(resolved.name)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="roadsentinel_shift_report_{stamp}.zip"'
        },
    )


@app.post("/api/reset")
def reset_logs() -> Dict[str, str]:
    with _state_lock:
        if _analysis_state["running"]:
            raise HTTPException(
                status_code=409, detail="Cannot reset logs while analysis is running."
            )

    db = ViolationDatabase(DB_PATH)
    try:
        db.clear_violations()
    finally:
        db.close()

    if EVIDENCE_DIR.exists():
        for file_path in EVIDENCE_DIR.iterdir():
            if file_path.is_file() and file_path.name != ".gitkeep":
                file_path.unlink(missing_ok=True)

    return {"status": "cleared"}
