"""Automated E-Challan PDF notice generator for RoadSentinel Vision using fpdf2."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from fpdf import FPDF

from security_utils import safe_resolve_evidence_path


FINE_SCHEDULE: Dict[str, str] = {
    "NO_HELMET": "INR 1,000",
    "TRIPLE_RIDING": "INR 1,000",
    "WRONG_SIDE": "INR 5,000",
    "ILLEGAL_PARKING": "INR 500",
}

VIOLATION_LABELS: Dict[str, str] = {
    "NO_HELMET": "Helmet Non-Compliance (NO_HELMET)",
    "TRIPLE_RIDING": "Triple Riding (TRIPLE_RIDING)",
    "WRONG_SIDE": "Wrong-Side Driving (WRONG_SIDE)",
    "ILLEGAL_PARKING": "Illegal On-Street Parking (ILLEGAL_PARKING)",
}


def _safe_latin1(text: str) -> str:
    return text.replace("—", "-").encode("latin-1", errors="replace").decode("latin-1")


def _register_font(pdf: FPDF) -> tuple[str, bool]:
    """Use Unicode TTF system font if available (Windows/Linux), else fall back to Helvetica."""
    candidates = []
    win_dir = os.environ.get("WINDIR")
    if win_dir:
        fonts_dir = Path(win_dir) / "Fonts"
        candidates.append((fonts_dir / "arial.ttf", fonts_dir / "arialbd.ttf"))

    candidates.extend(
        [
            (
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            ),
            (
                Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
                Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
            ),
        ]
    )
    for regular, bold in candidates:
        if regular.is_file():
            pdf.add_font("AppSans", "", str(regular))
            if bold.is_file():
                pdf.add_font("AppSans", "B", str(bold))
            else:
                pdf.add_font("AppSans", "B", str(regular))
            return "AppSans", True
    return "Helvetica", False


def _render_evidence_box(
    pdf: FPDF,
    title: str,
    image_path: str,
    x: float,
    y: float,
    w: float,
    h: float,
    font_family: str,
    unicode_ok: bool,
    allowed_base_dir: Optional[Path] = None,
) -> None:
    fmt = (lambda s: s) if unicode_ok else _safe_latin1
    pdf.set_xy(x, y)
    pdf.set_font(font_family, "B", 10)
    pdf.set_text_color(30, 41, 59)
    pdf.cell(w, 7, fmt(title), ln=1)

    box_y = y + 8
    pdf.set_draw_color(203, 213, 225)
    pdf.set_fill_color(248, 250, 252)
    pdf.rect(x, box_y, w, h, style="DF")

    img_file: Optional[Path] = None
    if image_path:
        try:
            candidate = safe_resolve_evidence_path(image_path, base_dir=allowed_base_dir)
            if candidate.is_file():
                img_file = candidate
        except ValueError:
            img_file = None

    if img_file is not None:
        try:
            pdf.image(str(img_file), x=x + 2, y=box_y + 2, w=w - 4, h=h - 4, keep_aspect_ratio=True)
            return
        except Exception:
            pass

    pdf.set_xy(x + 4, box_y + h / 2 - 4)
    pdf.set_font(font_family, "", 9)
    pdf.set_text_color(100, 116, 139)
    pdf.cell(w - 8, 8, fmt("Photographic evidence unavailable"), align="C")


def generate_challan_pdf(
    violation_record: Mapping[str, Any],
    allowed_base_dir: Optional[str | Path] = None,
) -> bytes:
    """Build an official-style Traffic Violation E-Challan PDF notice in memory."""
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    font_family, unicode_ok = _register_font(pdf)
    fmt = (lambda s: s) if unicode_ok else _safe_latin1

    record_id = int(violation_record.get("id") or 0)
    track_id = violation_record.get("track_id", "-")
    challan_id = f"RS-{record_id:06d}" if record_id > 0 else f"RS-TRK-{track_id}"
    timestamp = str(violation_record.get("timestamp", "N/A"))
    video_source = str(violation_record.get("video_source", "Unknown Source"))
    v_type = str(violation_record.get("violation_type", "UNKNOWN")).upper()
    v_label = VIOLATION_LABELS.get(v_type, v_type)
    vehicle_class = str(violation_record.get("vehicle_class", "vehicle")).title()
    plate_number = str(violation_record.get("plate_number") or "UNREADABLE")
    plate_valid = bool(violation_record.get("plate_valid_format", 0))
    ocr_conf = float(violation_record.get("ocr_confidence") or 0.0)
    fine_amount = FINE_SCHEDULE.get(v_type, "INR 1,000")

    # Header banner
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(10, 10, 190, 26, style="F")
    pdf.set_xy(14, 14)
    pdf.set_font(font_family, "B", 13)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(
        182,
        8,
        fmt("ROADSENTINEL VISION — AUTOMATED TRAFFIC ENFORCEMENT NOTICE"),
        ln=1,
    )
    pdf.set_x(14)
    pdf.set_font(font_family, "", 9)
    pdf.set_text_color(148, 163, 184)
    pdf.cell(
        182,
        6,
        fmt(f"Challan ID: {challan_id}   |   Issued: {timestamp}   |   Source: {video_source}"),
        ln=1,
    )

    # Notice metadata strip
    pdf.set_xy(10, 42)
    pdf.set_font(font_family, "B", 11)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(190, 8, fmt("Violation & Vehicle Details"), ln=1)

    rows = [
        ("Challan Reference ID", challan_id),
        ("Track ID", f"#{track_id}"),
        ("Timestamp (UTC/ISO)", timestamp),
        ("Camera / Video Source", video_source),
        ("Violation Type", v_label),
        ("Vehicle Class", vehicle_class),
        (
            "Extracted License Plate",
            f"{plate_number} ({'Valid Indian Format' if plate_valid else 'Unverified Format'})",
        ),
        ("ALPR OCR Confidence", f"{ocr_conf * 100.0:.1f}%"),
        ("Statutory Fine Amount", fine_amount),
    ]

    pdf.set_draw_color(203, 213, 225)
    for idx, (label, value) in enumerate(rows):
        y_row = pdf.get_y()
        fill = idx % 2 == 0
        pdf.set_fill_color(241, 245, 249) if fill else pdf.set_fill_color(255, 255, 255)
        pdf.set_x(10)
        pdf.set_font(font_family, "B", 9.5)
        pdf.set_text_color(51, 65, 85)
        pdf.cell(62, 8, fmt(f"  {label}"), border=1, fill=True)

        if label == "Statutory Fine Amount":
            pdf.set_font(font_family, "B", 10)
            pdf.set_text_color(185, 28, 28)
        else:
            pdf.set_font(font_family, "", 9.5)
            pdf.set_text_color(15, 23, 42)
        pdf.cell(128, 8, fmt(f"  {value}"), border=1, fill=True, ln=1)

    # Photographic Evidence Section
    ev_y = pdf.get_y() + 8
    pdf.set_xy(10, ev_y)
    pdf.set_font(font_family, "B", 11)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(190, 8, fmt("Photographic Evidence"), ln=1)

    img_y = ev_y + 9
    base_dir_path = Path(allowed_base_dir) if allowed_base_dir is not None else None
    _render_evidence_box(
        pdf,
        "Full Vehicle Snapshot",
        str(violation_record.get("vehicle_image_path", "")),
        x=10,
        y=img_y,
        w=92,
        h=68,
        font_family=font_family,
        unicode_ok=unicode_ok,
        allowed_base_dir=base_dir_path,
    )
    _render_evidence_box(
        pdf,
        "Preprocessed License Plate Crop",
        str(violation_record.get("plate_image_path", "")),
        x=108,
        y=img_y,
        w=92,
        h=68,
        font_family=font_family,
        unicode_ok=unicode_ok,
        allowed_base_dir=base_dir_path,
    )

    # Footer
    pdf.set_xy(10, img_y + 84)
    pdf.set_draw_color(226, 232, 240)
    pdf.line(10, img_y + 82, 200, img_y + 82)
    pdf.set_font(font_family, "", 8.5)
    pdf.set_text_color(100, 116, 139)
    pdf.multi_cell(
        190,
        5,
        fmt(
            "This automated enforcement notice was generated by RoadSentinel Vision AI "
            "(YOLO11 + ByteTrack + EasyOCR ALPR). Verify photographic evidence prior to final adjudication."
        ),
    )

    return bytes(pdf.output())
