"""RoadSentinel Vision — Human-Centric AI Traffic Enforcement & Kerbside Flow Intelligence."""

from __future__ import annotations

from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional
import zipfile

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from alpr.plate_recognizer import LicensePlateRecognizer, validate_indian_plate
from dashboard.challan_generator import FINE_SCHEDULE, generate_challan_pdf
from detector.heatmap import CongestionHeatmap
from detector.violation_engine import TrafficViolationDetector, render_roi_preview
from security_utils import (
    escape_html,
    safe_resolve_evidence_path,
    safe_resolve_path,
    validate_and_save_video_upload,
)
from storage.database import ViolationDatabase


MODEL_PATH = os.getenv("ROADSENTINEL_MODEL_PATH", "yolo11n.pt")
CONFIG_PATH = Path(os.getenv("ROADSENTINEL_CONFIG_PATH", "config/zones.json"))
DB_PATH = Path(os.getenv("ROADSENTINEL_DB_PATH", "outputs/violations.db"))
EVIDENCE_DIR = Path(os.getenv("ROADSENTINEL_EVIDENCE_DIR", "outputs/evidence"))
SAMPLE_DIR = Path(os.getenv("ROADSENTINEL_SAMPLE_DIR", "data/sample_videos"))
ANNOTATED_VIDEO_PATH = Path("outputs/annotated_phase2.mp4")
HEATMAP_IMAGE_PATH = Path("outputs/latest_heatmap.jpg")
HEATMAP_GRID_PATH = Path("outputs/latest_heatmap.npy")
REFERENCE_FRAME_PATH = Path("outputs/latest_reference_frame.jpg")

VIOLATION_TYPES = [
    "NO_HELMET",
    "TRIPLE_RIDING",
    "WRONG_SIDE",
    "ILLEGAL_PARKING",
]

VIOLATION_BADGES: Dict[str, str] = {
    "NO_HELMET": "NO HELMET",
    "TRIPLE_RIDING": "TRIPLE RIDING",
    "WRONG_SIDE": "WRONG SIDE",
    "ILLEGAL_PARKING": "ILLEGAL PARKING",
}

VIOLATION_PILL_STYLES: Dict[str, Dict[str, str]] = {
    "NO_HELMET": {"bg": "#FEF3C7", "text": "#92400E", "dot": "#F59E0B"},
    "TRIPLE_RIDING": {"bg": "#FFEDD5", "text": "#9A3412", "dot": "#F97316"},
    "WRONG_SIDE": {"bg": "#FFE4E6", "text": "#9F1239", "dot": "#F43F5E"},
    "ILLEGAL_PARKING": {"bg": "#EDE9FE", "text": "#5B21B6", "dot": "#8B5CF6"},
}

CHART_COLORS: Dict[str, str] = {
    "NO_HELMET": "#F59E0B",
    "TRIPLE_RIDING": "#F97316",
    "WRONG_SIDE": "#F43F5E",
    "ILLEGAL_PARKING": "#8B5CF6",
}

COLORMAP_OPTIONS: Dict[str, int] = {
    "JET": cv2.COLORMAP_JET,
    "INFERNO": cv2.COLORMAP_INFERNO,
    "TURBO": cv2.COLORMAP_TURBO,
}


st.set_page_config(
    page_title="RoadSentinel Vision | Traffic & Parking AI",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_spatial_alabaster_styles() -> None:
    st.html(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

            html, body, [class*="css"] {
                font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
                color: #1E293B;
            }
            .stApp {
                background: radial-gradient(circle at 88% 8%, rgba(13, 148, 136, 0.06) 0%, #FAF8F5 46%, #F4F0E8 100%);
                color: #1E293B;
            }
            /* Declutter default Streamlit chrome & open breathing room */
            header[data-testid="stHeader"] {
                background: transparent !important;
                height: 2.2rem !important;
            }
            #MainMenu, footer, [data-testid="stDeployButton"], [data-testid="stToolbar"] {
                visibility: hidden !important;
                height: 0 !important;
            }
            .block-container {
                padding-top: 2.6rem !important;
                padding-bottom: 2.5rem !important;
                max-width: 1440px;
            }
            section[data-testid="stSidebar"] {
                background-color: #F2EFE9;
                border-right: 1px solid rgba(214, 208, 198, 0.8);
            }

            /* Hero Banner */
            .rs-hero {
                display: flex;
                flex-wrap: wrap;
                justify-content: space-between;
                align-items: center;
                gap: 16px;
                background: rgba(255, 255, 255, 0.78);
                backdrop-filter: blur(14px);
                -webkit-backdrop-filter: blur(14px);
                border: 1px solid rgba(214, 208, 198, 0.65);
                border-radius: 16px;
                padding: 20px 26px;
                margin-bottom: 18px;
                box-shadow: 0 8px 24px -6px rgba(45, 40, 34, 0.06);
            }
            .rs-wordmark {
                margin: 0;
                font-size: 1.65rem;
                font-weight: 700;
                letter-spacing: -0.02em;
                color: #1E293B;
            }
            .rs-wordmark-accent {
                color: #0D9488;
            }
            .rs-subtitle {
                margin: 4px 0 0 0;
                font-size: 0.92rem;
                font-weight: 500;
                color: #64748B;
            }
            .rs-status-pill {
                display: inline-flex;
                align-items: center;
                gap: 8px;
                padding: 8px 15px;
                border-radius: 999px;
                background: rgba(13, 148, 136, 0.10);
                border: 1px solid rgba(13, 148, 136, 0.28);
                color: #0F766E;
                font-family: 'JetBrains Mono', monospace;
                font-size: 0.76rem;
                font-weight: 600;
                letter-spacing: 0.04em;
            }
            .rs-breath-dot {
                width: 8px;
                height: 8px;
                border-radius: 50%;
                background: #0D9488;
                animation: rsBreathe 2.4s ease-in-out infinite;
            }
            @keyframes rsBreathe {
                0%, 100% { opacity: 1; transform: scale(1); box-shadow: 0 0 0 0 rgba(13, 148, 136, 0.45); }
                50% { opacity: 0.65; transform: scale(1.18); box-shadow: 0 0 0 6px rgba(13, 148, 136, 0); }
            }

            /* Spatial Glassmorphic Cards */
            .rs-kpi-grid {
                display: grid;
                grid-template-columns: repeat(5, minmax(0, 1fr));
                gap: 14px;
                margin-bottom: 18px;
            }
            @media (max-width: 1100px) {
                .rs-kpi-grid {
                    grid-template-columns: repeat(2, minmax(0, 1fr));
                }
            }
            .rs-kpi-card {
                background: rgba(255, 255, 255, 0.78);
                backdrop-filter: blur(14px);
                -webkit-backdrop-filter: blur(14px);
                border: 1px solid rgba(214, 208, 198, 0.65);
                border-radius: 16px;
                padding: 16px 18px;
                box-shadow: 0 8px 24px -6px rgba(45, 40, 34, 0.06);
                transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.25s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.25s ease;
                position: relative;
                overflow: hidden;
            }
            .rs-kpi-card:hover {
                transform: translateY(-2px);
                box-shadow: 0 14px 28px -8px rgba(45, 40, 34, 0.10);
                border-color: rgba(13, 148, 136, 0.35);
            }
            .rs-kpi-top {
                position: absolute;
                top: 0;
                left: 0;
                right: 0;
                height: 4px;
            }
            .rs-kpi-label {
                font-size: 0.80rem;
                font-weight: 600;
                color: #64748B;
                margin-bottom: 6px;
            }
            .rs-kpi-value {
                font-family: 'JetBrains Mono', monospace;
                font-size: 1.85rem;
                font-weight: 700;
                font-variant-numeric: tabular-nums;
                color: #1E293B;
                line-height: 1.15;
            }
            .rs-kpi-sub {
                margin-top: 6px;
                font-size: 0.76rem;
                font-weight: 500;
                color: #64748B;
            }

            /* Guided 3-Step Onboarding Strip */
            .rs-onboard-strip {
                display: grid;
                grid-template-columns: repeat(3, minmax(0, 1fr));
                gap: 14px;
                background: rgba(255, 255, 255, 0.78);
                backdrop-filter: blur(14px);
                border: 1px solid rgba(214, 208, 198, 0.65);
                border-radius: 16px;
                padding: 16px 20px;
                margin-bottom: 18px;
                box-shadow: 0 8px 24px -6px rgba(45, 40, 34, 0.06);
            }
            @media (max-width: 900px) {
                .rs-onboard-strip { grid-template-columns: 1fr; }
            }
            .rs-step-item {
                display: flex;
                align-items: flex-start;
                gap: 12px;
            }
            .rs-step-num {
                flex-shrink: 0;
                width: 28px;
                height: 28px;
                border-radius: 999px;
                background: rgba(13, 148, 136, 0.12);
                color: #0D9488;
                border: 1px solid rgba(13, 148, 136, 0.25);
                display: flex;
                align-items: center;
                justify-content: center;
                font-family: 'JetBrains Mono', monospace;
                font-size: 0.80rem;
                font-weight: 700;
            }
            .rs-step-title {
                font-size: 0.86rem;
                font-weight: 700;
                color: #1E293B;
                margin: 0;
            }
            .rs-step-desc {
                font-size: 0.77rem;
                color: #64748B;
                margin: 2px 0 0 0;
            }

            /* Pastel Violation Pill Badges */
            .rs-pill {
                display: inline-flex;
                align-items: center;
                gap: 6px;
                padding: 4px 11px;
                border-radius: 999px;
                font-size: 0.76rem;
                font-weight: 700;
                letter-spacing: 0.03em;
            }
            .rs-pill-dot {
                width: 7px;
                height: 7px;
                border-radius: 50%;
            }
            .rs-mono {
                font-family: 'JetBrains Mono', monospace;
            }

            /* Soften Streamlit bordered containers & expanders */
            div[data-testid="stVerticalBlockBorderWrapper"] {
                background: rgba(255, 255, 255, 0.78);
                backdrop-filter: blur(14px);
                border: 1px solid rgba(214, 208, 198, 0.65) !important;
                border-radius: 16px !important;
                box-shadow: 0 8px 24px -6px rgba(45, 40, 34, 0.06);
                transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.25s cubic-bezier(0.22, 1, 0.36, 1);
            }
            div[data-testid="stMetric"] {
                background: rgba(255, 255, 255, 0.78);
                backdrop-filter: blur(14px);
                border: 1px solid rgba(214, 208, 198, 0.65);
                border-radius: 14px;
                padding: 12px 14px;
                box-shadow: 0 6px 18px -6px rgba(45, 40, 34, 0.05);
            }
            div[data-testid="stMetricValue"] {
                font-family: 'JetBrains Mono', monospace;
                color: #1E293B;
            }
            .rs-zone-chip {
                background: rgba(255, 255, 255, 0.85);
                border: 1px solid rgba(214, 208, 198, 0.7);
                border-radius: 12px;
                padding: 10px 14px;
                margin-bottom: 8px;
            }
        </style>
        """
    )


def render_violation_badge_html(violation_type: str) -> str:
    vtype = str(violation_type).upper()
    label = escape_html(VIOLATION_BADGES.get(vtype, vtype))
    style = VIOLATION_PILL_STYLES.get(
        vtype,
        {"bg": "#E0F2FE", "text": "#075985", "dot": "#0284C7"},
    )
    return (
        f'<span class="rs-pill" style="background:{style["bg"]}; color:{style["text"]};">'
        f'<span class="rs-pill-dot" style="background:{style["dot"]};"></span>'
        f"{label}</span>"
    )


def render_kpi_strip(stats: Dict[str, int]) -> None:
    total = sum(stats.values())

    def _share(val: int) -> str:
        if total <= 0:
            return "Awaiting telemetry"
        pct = round((val / total) * 100.0)
        return f"{pct}% of total alerts"

    cards = [
        ("Total Violations", total, "Active enforcement shift", "#0D9488"),
        ("Helmet Non-Compliance", stats.get("NO_HELMET", 0), _share(stats.get("NO_HELMET", 0)), "#F59E0B"),
        ("Triple Riding", stats.get("TRIPLE_RIDING", 0), _share(stats.get("TRIPLE_RIDING", 0)), "#F97316"),
        ("Wrong-Side Driving", stats.get("WRONG_SIDE", 0), _share(stats.get("WRONG_SIDE", 0)), "#F43F5E"),
        ("Illegal Parking", stats.get("ILLEGAL_PARKING", 0), _share(stats.get("ILLEGAL_PARKING", 0)), "#8B5CF6"),
    ]
    items_html = []
    for label, value, sub, accent in cards:
        items_html.append(
            f'<div class="rs-kpi-card">'
            f'<div class="rs-kpi-top" style="background:{accent};"></div>'
            f'<div class="rs-kpi-label">{escape_html(label)}</div>'
            f'<div class="rs-kpi-value">{int(value)}</div>'
            f'<div class="rs-kpi-sub">{escape_html(sub)}</div>'
            f"</div>"
        )
    st.html(f'<div class="rs-kpi-grid">{"".join(items_html)}</div>')


def render_onboarding_strip() -> None:
    st.html(
        """
        <div class="rs-onboard-strip">
            <div class="rs-step-item">
                <div class="rs-step-num">1</div>
                <div>
                    <p class="rs-step-title">Select or Upload Road Feed</p>
                    <p class="rs-step-desc">Upload an .mp4/.avi/.mov/.mkv clip or pick an existing sample feed in the sidebar.</p>
                </div>
            </div>
            <div class="rs-step-item">
                <div class="rs-step-num">2</div>
                <div>
                    <p class="rs-step-title">Calibrate / Preview AI Zones</p>
                    <p class="rs-step-desc">Toggle the ROI Zone Overlay to verify no-parking polygons and directional lane vectors.</p>
                </div>
            </div>
            <div class="rs-step-item">
                <div class="rs-step-num">3</div>
                <div>
                    <p class="rs-step-title">Run Sentinel Analysis &amp; Export E-Challans</p>
                    <p class="rs-step-desc">Stream live telemetry, inspect OCR plates, and generate official PDF E-Challan notices.</p>
                </div>
            </div>
        </div>
        """
    )


def load_zones_config() -> Dict[str, Any]:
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


def save_thresholds(conf_threshold: float, parking_dwell_seconds: float) -> None:
    cfg = load_zones_config()
    thresholds = cfg.setdefault("thresholds", {})
    changed = (
        abs(float(thresholds.get("conf_threshold", 0.4)) - conf_threshold) > 1e-6
        or abs(float(thresholds.get("parking_dwell_seconds", 15.0)) - parking_dwell_seconds)
        > 1e-6
    )
    if not changed:
        return
    thresholds["conf_threshold"] = round(float(conf_threshold), 2)
    thresholds["parking_dwell_seconds"] = round(float(parking_dwell_seconds), 1)
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CONFIG_PATH.open("w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)
        fh.write("\n")


@st.cache_resource
def get_recognizer() -> LicensePlateRecognizer:
    return LicensePlateRecognizer()


def list_sample_videos() -> List[Path]:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    exts = {".mp4", ".avi", ".mov", ".mkv"}
    return sorted(
        p for p in SAMPLE_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts
    )


def get_preview_base_frame(video_path: Optional[Path]) -> np.ndarray:
    if video_path is not None and video_path.is_file():
        cap = cv2.VideoCapture(str(video_path))
        try:
            ok, frame = cap.read()
            if ok and frame is not None:
                return frame
        finally:
            cap.release()

    if REFERENCE_FRAME_PATH.is_file():
        ref = cv2.imread(str(REFERENCE_FRAME_PATH))
        if ref is not None:
            return ref

    canvas = np.full((480, 640, 3), 235, dtype=np.uint8)
    cv2.rectangle(canvas, (35, 80), (625, 470), (212, 206, 196), -1)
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


def render_interactive_heatmap(alpha: float, colormap_name: str) -> Optional[np.ndarray]:
    cmap = COLORMAP_OPTIONS.get(colormap_name, cv2.COLORMAP_JET)
    if HEATMAP_GRID_PATH.is_file() and REFERENCE_FRAME_PATH.is_file():
        grid = np.load(str(HEATMAP_GRID_PATH))
        ref = cv2.imread(str(REFERENCE_FRAME_PATH))
        if ref is not None and grid.ndim == 2:
            hm = CongestionHeatmap(frame_shape=ref.shape[:2])
            hm.grid = grid.astype(np.float32)
            return hm.render_overlay(ref, alpha=alpha, colormap=cmap)

    if HEATMAP_IMAGE_PATH.is_file():
        heat_img = cv2.imread(str(HEATMAP_IMAGE_PATH))
        if heat_img is not None:
            if REFERENCE_FRAME_PATH.is_file():
                ref = cv2.imread(str(REFERENCE_FRAME_PATH))
                if ref is not None and ref.shape == heat_img.shape:
                    gray = cv2.cvtColor(heat_img, cv2.COLOR_BGR2GRAY)
                    recolored = cv2.applyColorMap(gray, cmap)
                    return cv2.addWeighted(ref, 1.0 - alpha, recolored, alpha, 0)
            return heat_img
    return None


def build_shift_report_zip(records: List[Dict[str, Any]]) -> bytes:
    """Create an in-memory ZIP containing the shift CSV report and evidence snapshots."""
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

        added_files: set[str] = set()
        for rec in records:
            for key in ("vehicle_image_path", "plate_image_path"):
                raw_p = str(rec.get(key, "")).strip()
                if not raw_p:
                    continue
                try:
                    resolved = safe_resolve_evidence_path(raw_p, base_dir=EVIDENCE_DIR)
                except ValueError:
                    continue
                if resolved.is_file() and resolved.name not in added_files:
                    zf.write(resolved, arcname=f"evidence/{resolved.name}")
                    added_files.add(resolved.name)

    return buf.getvalue()


def _fallback_raw_plate_from_vehicle(veh_path: Path) -> Optional[np.ndarray]:
    if not veh_path.is_file():
        return None
    img = cv2.imread(str(veh_path))
    if img is None or img.size == 0:
        return None
    h, w = img.shape[:2]
    return LicensePlateRecognizer.extract_plate_crop(img, [0, 0, w, h])


def run_live_pipeline(video_path: Path) -> Dict[str, int]:
    safe_video = safe_resolve_path(SAMPLE_DIR, video_path)
    cap = cv2.VideoCapture(str(safe_video))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {safe_video.name}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    ANNOTATED_VIDEO_PATH.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(ANNOTATED_VIDEO_PATH),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Unable to initialize VideoWriter for annotated output.")

    with st.container(border=True):
        st.subheader("Live Sentinel Telemetry HUD")
        hud_c1, hud_c2, hud_c3, hud_c4 = st.columns([1, 1, 1, 1.5])
        fps_metric = hud_c1.empty()
        veh_metric = hud_c2.empty()
        viol_metric = hud_c3.empty()
        ticker_slot = hud_c4.empty()
        progress_bar = st.progress(0.0, text="Initializing YOLO11 + ByteTrack + Async ALPR...")
        preview_slot = st.empty()

    db = ViolationDatabase(DB_PATH)
    recognizer = get_recognizer()
    detector = TrafficViolationDetector(
        model_path=MODEL_PATH,
        config_path=CONFIG_PATH,
        evidence_dir=EVIDENCE_DIR,
        fps=fps,
        plate_recognizer=recognizer,
        database=db,
        video_source=safe_video.name,
        enable_async_alpr=True,
    )
    heatmap = CongestionHeatmap(frame_shape=(height, width))

    frame_idx = 0
    live_violations = 0
    last_frame: np.ndarray | None = None
    t_start = time.monotonic()

    try:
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
            proc_fps = frame_idx / elapsed

            for evt in new_violations:
                live_violations += 1
                st.toast(
                    f"Alert Logged: {evt['violation_type']} (Track #{evt['track_id']})",
                    icon="🚨",
                )
                ticker_slot.markdown(
                    f"**Latest Violation Ticker:** `{evt['violation_type']}` | "
                    f"Track `#{evt['track_id']}` | `{evt['vehicle_class']}`"
                )

            if frame_idx % 3 == 0 or frame_idx == 1 or new_violations:
                fps_metric.metric("Current FPS", f"{proc_fps:.1f}")
                veh_metric.metric("Active Tracked Vehicles", len(vehicles))
                viol_metric.metric("Live Violation Counter", live_violations)
                if live_violations == 0:
                    ticker_slot.info("Latest Violation Ticker: Monitoring road stream...")

            if total_frames > 0:
                progress_bar.progress(
                    min(1.0, frame_idx / total_frames),
                    text=f"Processing frame {frame_idx}/{total_frames}...",
                )
            if frame_idx % 5 == 0 or frame_idx == 1:
                preview_slot.image(
                    cv2.cvtColor(blended, cv2.COLOR_BGR2RGB),
                    caption=f"Live Inference Stream — Frame {frame_idx}",
                    use_container_width=True,
                )
    finally:
        cap.release()
        writer.release()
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

    progress_bar.progress(1.0, text=f"Completed {frame_idx} frames.")
    stats = db.get_summary_stats()
    db.close()
    return stats


def reset_demo_logs() -> None:
    db = ViolationDatabase(DB_PATH)
    try:
        db.clear_violations()
    finally:
        db.close()

    if EVIDENCE_DIR.exists():
        for file_path in EVIDENCE_DIR.iterdir():
            if file_path.is_file() and file_path.name != ".gitkeep":
                file_path.unlink(missing_ok=True)


def build_category_chart(stats: Dict[str, int]) -> go.Figure:
    rows = [
        {
            "Category": VIOLATION_BADGES.get(vtype, vtype),
            "Type": vtype,
            "Count": int(stats.get(vtype, 0)),
        }
        for vtype in VIOLATION_TYPES
    ]
    df_cat = pd.DataFrame(rows)
    total = int(df_cat["Count"].sum())

    if total == 0:
        fig = px.bar(
            df_cat,
            x="Category",
            y="Count",
            color="Type",
            color_discrete_map=CHART_COLORS,
            title="Violation Breakdown by Category",
        )
        fig.update_traces(marker_line_width=0)
        fig.update_layout(
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Plus Jakarta Sans, sans-serif", color="#1E293B"),
            yaxis=dict(range=[0, 5], gridcolor="#E7E2D8", zerolinecolor="#E7E2D8"),
            xaxis=dict(gridcolor="#E7E2D8"),
            margin=dict(t=48, b=24, l=24, r=24),
        )
        fig.add_annotation(
            text="No violations logged yet",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.55,
            showarrow=False,
            font=dict(size=13, color="#64748B"),
        )
        return fig

    fig = px.pie(
        df_cat[df_cat["Count"] > 0],
        names="Category",
        values="Count",
        color="Type",
        color_discrete_map=CHART_COLORS,
        hole=0.58,
        title="Category Breakdown",
    )
    fig.update_traces(textposition="inside", textinfo="percent")
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#1E293B"),
        title_font_size=15,
        legend=dict(orientation="h", yanchor="top", y=-0.10, xanchor="center", x=0.5),
        margin=dict(t=52, b=42, l=16, r=16),
    )
    fig.add_annotation(
        text=f"<b>{total}</b><br><span style='font-size:11px;color:#64748B'>Total Alerts</span>",
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=18, color="#1E293B", family="JetBrains Mono, monospace"),
    )
    return fig


def build_timeline_chart(records: List[Dict[str, Any]]) -> go.Figure:
    if not records:
        fig = go.Figure()
        fig.update_layout(
            title="Violation Timeline Distribution",
            xaxis_title="Timestamp (UTC)",
            yaxis_title="Count",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Plus Jakarta Sans, sans-serif", color="#1E293B"),
            xaxis=dict(gridcolor="#E7E2D8"),
            yaxis=dict(range=[0, 5], gridcolor="#E7E2D8", zerolinecolor="#E7E2D8"),
            margin=dict(t=48, b=24, l=24, r=24),
        )
        fig.add_annotation(
            text="Run Sentinel analysis to populate timeline",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.55,
            showarrow=False,
            font=dict(size=13, color="#64748B"),
        )
        return fig

    df = pd.DataFrame(records)
    df["parsed_ts"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    df = df.dropna(subset=["parsed_ts"])
    if df.empty:
        return build_timeline_chart([])

    df["time_bucket"] = df["parsed_ts"].dt.strftime("%H:%M:%S")
    grouped = (
        df.groupby(["time_bucket", "violation_type"], as_index=False)
        .size()
        .rename(columns={"size": "Count"})
    )
    fig = px.bar(
        grouped,
        x="time_bucket",
        y="Count",
        color="violation_type",
        color_discrete_map=CHART_COLORS,
        title="Violation Timeline",
        labels={"time_bucket": "Time (UTC)", "violation_type": ""},
    )
    fig.update_traces(marker_cornerradius=6)
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#1E293B"),
        title_font_size=15,
        xaxis=dict(gridcolor="#E7E2D8"),
        yaxis=dict(gridcolor="#E7E2D8", zerolinecolor="#E7E2D8"),
        legend=dict(orientation="h", yanchor="top", y=-0.26, xanchor="center", x=0.5),
        margin=dict(t=52, b=64, l=24, r=24),
    )
    return fig


def main() -> None:
    inject_spatial_alabaster_styles()

    st.html(
        """
        <div class="rs-hero">
            <div>
                <p class="rs-wordmark">
                    Road<span class="rs-wordmark-accent">Sentinel</span> Vision
                </p>
                <p class="rs-subtitle">
                    Human-Centric AI Traffic Enforcement &amp; Kerbside Flow Intelligence
                </p>
            </div>
            <div class="rs-status-pill">
                <span class="rs-breath-dot"></span>
                <span>SENTINEL ENGINE ONLINE • READY</span>
            </div>
        </div>
        """
    )

    config = load_zones_config()
    thresholds = config.get("thresholds", {})
    default_conf = float(thresholds.get("conf_threshold", 0.4))
    default_dwell = float(thresholds.get("parking_dwell_seconds", 15.0))

    # --- Sidebar: 3 Clean Organized Sections ---
    st.sidebar.markdown("### RoadSentinel Vision")
    st.sidebar.caption("Spatial Mobility & Enforcement Console")

    # Section 1: Feed Source & AI Calibration
    st.sidebar.markdown("#### 1. Feed Source & AI Calibration")
    uploaded_file = st.sidebar.file_uploader(
        "Upload Road / Dashcam Video",
        type=["mp4", "avi", "mov", "mkv"],
        help="Accepted formats: .mp4, .avi, .mov, .mkv up to 200 MB (magic-byte validated).",
    )
    selected_video: Optional[Path] = None
    if uploaded_file is not None:
        upload_key = f"{uploaded_file.name}:{uploaded_file.size}"
        if st.session_state.get("last_upload_key") != upload_key:
            try:
                saved_path = validate_and_save_video_upload(uploaded_file, SAMPLE_DIR)
                st.session_state["last_upload_key"] = upload_key
                st.session_state["last_uploaded_path"] = str(saved_path)
                st.sidebar.success(f"Validated upload: `{saved_path.name}`")
            except ValueError as exc:
                st.sidebar.error(f"Upload rejected: {exc}")
        if st.session_state.get("last_uploaded_path"):
            cand = Path(st.session_state["last_uploaded_path"])
            if cand.is_file():
                selected_video = cand

    existing_videos = list_sample_videos()
    if existing_videos:
        names = [p.name for p in existing_videos]
        default_idx = (
            names.index(selected_video.name)
            if selected_video and selected_video.name in names
            else 0
        )
        chosen_name = st.sidebar.selectbox(
            "Active Video Feed",
            options=names,
            index=default_idx,
            help="Select a validated video inside data/sample_videos/.",
        )
        selected_video = safe_resolve_path(SAMPLE_DIR, chosen_name)
    elif selected_video is None:
        st.sidebar.info("Upload a video clip above to activate Sentinel analysis.")

    show_roi_preview = st.sidebar.toggle(
        "Interactive ROI Zone Overlay",
        value=False,
        help="Preview calibrated no-parking polygons and directional lane vectors before inference.",
    )

    run_btn = st.sidebar.button(
        "Run Sentinel Analysis",
        type="primary",
        use_container_width=True,
        disabled=selected_video is None,
    )

    # Section 2: Detection Sensitivity
    st.sidebar.divider()
    st.sidebar.markdown("#### 2. Detection Sensitivity")
    conf_val = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.95,
        value=min(0.95, max(0.10, default_conf)),
        step=0.05,
        help="Minimum YOLO11 confidence required to track vehicles and riders (higher reduces false alerts).",
    )
    dwell_val = st.sidebar.slider(
        "Parking Dwell Limit (sec)",
        min_value=1.0,
        max_value=60.0,
        value=min(60.0, max(1.0, default_dwell)),
        step=1.0,
        help="How long a vehicle must remain stationary inside a no-parking polygon before triggering an alert.",
    )
    save_thresholds(conf_val, dwell_val)

    # Load DB records for KPIs, shift export, and tabs
    db = ViolationDatabase(DB_PATH)
    try:
        stats = db.get_summary_stats()
        all_records = db.get_all_violations(violation_type=None, limit=500)
    finally:
        db.close()

    # Section 3: Shift Maintenance
    st.sidebar.divider()
    st.sidebar.markdown("#### 3. Shift Maintenance")
    shift_zip_bytes = build_shift_report_zip(all_records)
    shift_stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    st.sidebar.download_button(
        label="Export Full Shift Report (CSV + ZIP)",
        data=shift_zip_bytes,
        file_name=f"roadsentinel_shift_report_{shift_stamp}.zip",
        mime="application/zip",
        use_container_width=True,
    )

    with st.sidebar.popover("Clear / Reset Demo Logs", use_container_width=True):
        st.warning("This permanently deletes all logged violations and evidence crops.")
        confirm_wipe = st.checkbox(
            "Confirm permanent log reset",
            key="confirm_reset_checkbox",
        )
        if st.button(
            "Confirm Reset",
            type="primary",
            disabled=not confirm_wipe,
            use_container_width=True,
        ):
            reset_demo_logs()
            st.toast("Shift violation database and evidence snapshots cleared.", icon="🧹")
            time.sleep(0.2)
            st.rerun()

    # Guided 3-Step Workflow Strip on initial load / empty state
    total_count = sum(stats.values())
    if total_count == 0 or not ANNOTATED_VIDEO_PATH.is_file():
        render_onboarding_strip()

    # Optional Interactive ROI Zone Previewer
    if show_roi_preview:
        with st.container(border=True):
            st.subheader("Interactive ROI Zone Calibration Preview")
            preview_base = get_preview_base_frame(selected_video)
            roi_img = render_roi_preview(preview_base, config)
            p_left, p_right = st.columns([2.2, 1])
            with p_left:
                st.image(
                    cv2.cvtColor(roi_img, cv2.COLOR_BGR2RGB),
                    caption="Configured No-Parking Polygons (Red) & Directional Lane Vectors (Cyan)",
                    use_container_width=True,
                )
            with p_right:
                st.markdown("**Active Spatial Rules**")
                st.caption(
                    f"No-Parking Polygons: `{len(config.get('no_parking_polygons', []))}`"
                )
                for lane in config.get("lane_zones", []):
                    safe_name = escape_html(lane.get("name", "lane"))
                    vec = lane.get("expected_vector", [0.0, -1.0])
                    st.html(
                        f'<div class="rs-zone-chip">'
                        f'<strong style="color:#0D9488;">{safe_name}</strong><br/>'
                        f'<span class="rs-mono" style="color:#64748B;font-size:0.80rem;">'
                        f'Expected Vector: [{float(vec[0]):.2f}, {float(vec[1]):.2f}]'
                        f"</span></div>"
                    )

    # Execute Live Inference if triggered
    if run_btn and selected_video is not None:
        try:
            run_live_pipeline(selected_video)
            st.toast("Sentinel video analysis and ALPR extraction completed!", icon="✅")
            st.rerun()
        except Exception as exc:
            st.error(f"Pipeline execution error: {exc}")

    # Top KPI Metric Strip (5 gentle spatial glass cards)
    render_kpi_strip(stats)

    tab1, tab2 = st.tabs(
        [
            "Spatial Vision & Kerbside Flow",
            "Evidence Vault & E-Challan Studio",
        ]
    )

    with tab1:
        col_vid, col_heat = st.columns(2)
        with col_vid:
            with st.container(border=True):
                st.subheader("Annotated Sentinel Stream")
                if ANNOTATED_VIDEO_PATH.is_file() and ANNOTATED_VIDEO_PATH.stat().st_size > 0:
                    st.video(str(ANNOTATED_VIDEO_PATH))
                    st.caption("YOLO11 + ByteTrack tracking overlay (`outputs/annotated_phase2.mp4`).")
                else:
                    st.info(
                        "No processed stream saved at `outputs/annotated_phase2.mp4` yet. "
                        "Select or upload a clip in the sidebar and click **Run Sentinel Analysis**."
                    )

        with col_heat:
            with st.container(border=True):
                st.subheader("Interactive Congestion Heatmap")
                hm_ctrl1, hm_ctrl2 = st.columns(2)
                heatmap_alpha = hm_ctrl1.slider(
                    "Heatmap Opacity",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.45,
                    step=0.05,
                )
                heatmap_cmap = hm_ctrl2.selectbox(
                    "Colormap",
                    options=list(COLORMAP_OPTIONS.keys()),
                    index=0,
                )

                rendered_hm = render_interactive_heatmap(heatmap_alpha, heatmap_cmap)
                if rendered_hm is not None:
                    st.image(
                        cv2.cvtColor(rendered_hm, cv2.COLOR_BGR2RGB),
                        caption=f"Kerbside Dwell & Flow Density ({heatmap_cmap} · opacity {heatmap_alpha:.2f})",
                        use_container_width=True,
                    )
                else:
                    st.info("No congestion heatmap generated at `outputs/latest_heatmap.jpg` yet.")

                st.caption(
                    "Stationary vehicles are weighted 3.0x higher than moving traffic so prolonged "
                    "kerbside parking bottlenecks stand out clearly."
                )

        chart_left, chart_right = st.columns(2)
        with chart_left:
            with st.container(border=True):
                st.plotly_chart(build_category_chart(stats), use_container_width=True)
        with chart_right:
            with st.container(border=True):
                st.plotly_chart(build_timeline_chart(all_records), use_container_width=True)

    with tab2:
        with st.container(border=True):
            st.subheader("Evidence Vault & Filter Controls")
            pill_options = ["ALL", *VIOLATION_TYPES]
            if hasattr(st, "pills"):
                chosen_cat = st.pills(
                    "Violation Category",
                    options=pill_options,
                    default="ALL",
                    format_func=lambda v: "All Alerts" if v == "ALL" else VIOLATION_BADGES.get(v, v),
                )
                active_cat = chosen_cat or "ALL"
            else:
                active_cat = st.radio(
                    "Violation Category",
                    options=pill_options,
                    horizontal=True,
                )
            search_query = st.text_input(
                "Plate / Track Search",
                placeholder="e.g. KA01AB1234 or #777",
            ).strip().lower()

        filtered_records = all_records
        if active_cat != "ALL":
            filtered_records = [
                r for r in filtered_records if str(r.get("violation_type", "")).upper() == active_cat
            ]
        if search_query:
            clean_q = search_query.lstrip("#")
            filtered_records = [
                r
                for r in filtered_records
                if clean_q in str(r.get("plate_number", "")).lower()
                or clean_q in str(r.get("track_id", "")).lower()
                or clean_q in str(r.get("video_source", "")).lower()
                or clean_q in str(r.get("violation_type", "")).lower()
            ]

        if not filtered_records:
            st.info("No matching violation records found in `outputs/violations.db`.")
        else:
            table_rows = [
                {
                    "ID": f"RS-{int(r['id']):06d}",
                    "Timestamp": r["timestamp"],
                    "Track ID": f"#{r['track_id']}",
                    "Violation": VIOLATION_BADGES.get(
                        r["violation_type"], r["violation_type"]
                    ),
                    "Vehicle": str(r["vehicle_class"]).title(),
                    "Plate Number": r["plate_number"],
                    "OCR Confidence": f"{float(r['ocr_confidence']) * 100.0:.1f}%",
                    "Verified Format": bool(r.get("plate_valid_format", 0)),
                    "Fine": FINE_SCHEDULE.get(r["violation_type"], "INR 1,000"),
                }
                for r in filtered_records
            ]
            st.dataframe(
                pd.DataFrame(table_rows),
                use_container_width=True,
                hide_index=True,
            )

            st.subheader("Evidence Inspection Studio")
            for rec in filtered_records:
                rec_id = int(rec["id"])
                vtype = str(rec["violation_type"]).upper()
                badge = VIOLATION_BADGES.get(vtype, vtype)
                ocr_conf = float(rec.get("ocr_confidence") or 0.0)
                safe_plate = escape_html(rec.get("plate_number", "UNREADABLE"))
                safe_source = escape_html(rec.get("video_source", "Unknown"))
                safe_vclass = escape_html(str(rec.get("vehicle_class", "vehicle")).title())
                safe_fine = escape_html(FINE_SCHEDULE.get(vtype, "INR 1,000"))

                header = (
                    f"Challan RS-{rec_id:06d} | {badge} | "
                    f"Track #{rec['track_id']} | Plate: {rec['plate_number']} "
                    f"({ocr_conf * 100.0:.1f}%)"
                )
                with st.expander(header, expanded=False):
                    st.html(
                        f'<div style="display:flex;flex-wrap:wrap;gap:14px;align-items:center;margin-bottom:10px;">'
                        f'{render_violation_badge_html(vtype)}'
                        f'<span style="color:#475569;">Vehicle: <strong style="color:#1E293B;">{safe_vclass}</strong></span>'
                        f'<span style="color:#475569;">Plate: <strong class="rs-mono" style="color:#0F766E;">{safe_plate}</strong></span>'
                        f'<span style="color:#475569;">Fine: <strong style="color:#9F1239;">{safe_fine}</strong></span>'
                        f'<span style="color:#64748B;">Source: <code class="rs-mono">{safe_source}</code></span>'
                        f"</div>"
                    )

                    # Safely resolve evidence paths
                    veh_path: Optional[Path] = None
                    plate_path: Optional[Path] = None
                    raw_plate_path: Optional[Path] = None

                    raw_veh_str = str(rec.get("vehicle_image_path", "")).strip()
                    raw_plate_str = str(rec.get("plate_image_path", "")).strip()
                    if raw_veh_str:
                        try:
                            cand = safe_resolve_evidence_path(raw_veh_str, base_dir=EVIDENCE_DIR)
                            if cand.is_file():
                                veh_path = cand
                        except ValueError:
                            veh_path = None
                    if raw_plate_str:
                        try:
                            cand = safe_resolve_evidence_path(raw_plate_str, base_dir=EVIDENCE_DIR)
                            if cand.is_file():
                                plate_path = cand
                        except ValueError:
                            plate_path = None

                    cand_raw_name = f"raw_plate_{rec['track_id']}_{vtype}.jpg"
                    try:
                        cand_raw = safe_resolve_path(EVIDENCE_DIR, cand_raw_name)
                        if cand_raw.is_file():
                            raw_plate_path = cand_raw
                    except ValueError:
                        raw_plate_path = None

                    # 3-Column Evidence Studio Layout:
                    # (1) Full Vehicle Context Snapshot
                    # (2) Raw vs. CLAHE-Enhanced Plate Comparison + Teal Confidence Meter
                    # (3) Operator Verification & Official E-Challan Download
                    col_snap, col_ocr, col_ops = st.columns([1.15, 1.35, 1.1])

                    with col_snap:
                        st.markdown("**1. Full Vehicle Context**")
                        if veh_path is not None:
                            st.image(str(veh_path), use_container_width=True)
                        else:
                            st.caption("Snapshot unavailable.")

                    with col_ocr:
                        st.markdown("**2. Raw vs. CLAHE OCR Plate**")
                        sub_raw, sub_clahe = st.columns(2)
                        with sub_raw:
                            st.caption("Raw Plate Crop")
                            if raw_plate_path is not None:
                                st.image(str(raw_plate_path), use_container_width=True)
                            elif veh_path is not None:
                                fallback_crop = _fallback_raw_plate_from_vehicle(veh_path)
                                if fallback_crop is not None:
                                    st.image(
                                        cv2.cvtColor(fallback_crop, cv2.COLOR_BGR2RGB),
                                        use_container_width=True,
                                    )
                                else:
                                    st.caption("Unavailable.")
                            else:
                                st.caption("Unavailable.")

                        with sub_clahe:
                            st.caption("CLAHE Enhanced")
                            if plate_path is not None:
                                st.image(str(plate_path), use_container_width=True)
                            else:
                                st.caption("Unavailable.")

                        st.progress(
                            min(1.0, max(0.0, ocr_conf)),
                            text=f"ALPR Confidence: {ocr_conf * 100.0:.1f}%",
                        )

                    with col_ops:
                        st.markdown("**3. Operator Verify & Export**")
                        edited_plate = st.text_input(
                            "License Plate",
                            value=str(rec.get("plate_number", "")),
                            key=f"edit_plate_{rec_id}",
                        )
                        if st.button(
                            "Confirm / Update Plate",
                            key=f"verify_btn_{rec_id}",
                            use_container_width=True,
                        ):
                            clean_val = edited_plate.strip().upper()
                            db_up = ViolationDatabase(DB_PATH)
                            try:
                                db_up.update_plate_verification(
                                    rec_id,
                                    clean_val,
                                    plate_valid_format=validate_indian_plate(clean_val) or bool(clean_val),
                                )
                            finally:
                                db_up.close()
                            st.toast(f"Verified plate {clean_val} for RS-{rec_id:06d}", icon="✅")
                            st.rerun()

                        pdf_bytes = generate_challan_pdf(rec, allowed_base_dir=EVIDENCE_DIR)
                        if st.download_button(
                            label="Download Official E-Challan PDF",
                            data=pdf_bytes,
                            file_name=f"challan_RS_{rec_id:06d}_{vtype}.pdf",
                            mime="application/pdf",
                            key=f"dl_challan_{rec_id}",
                            type="primary",
                            use_container_width=True,
                        ):
                            st.toast(f"Generated E-Challan RS-{rec_id:06d}", icon="📄")


if __name__ == "__main__":
    main()
