"""Phase 3 verification script for E-Challan PDF generation and database integration."""

from __future__ import annotations

from pathlib import Path
import tempfile

import cv2
import numpy as np

from dashboard.challan_generator import generate_challan_pdf
from storage.database import ViolationDatabase


def _write_dummy_images(veh_path: Path, plate_path: Path) -> None:
    veh_img = np.full((180, 320, 3), 65, dtype=np.uint8)
    cv2.rectangle(veh_img, (40, 30), (280, 150), (140, 140, 140), -1)
    cv2.putText(veh_img, "VEHICLE", (95, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imwrite(str(veh_path), veh_img)

    plate_img = np.full((80, 260, 3), 245, dtype=np.uint8)
    cv2.putText(plate_img, "KA01AB1234", (18, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (15, 15, 15), 3)
    cv2.imwrite(str(plate_path), plate_img)


def main() -> int:
    db_path = Path("outputs/violations.db")
    db = ViolationDatabase(db_path)
    inserted_id: int | None = None

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        veh_path = tmp / "dummy_veh.jpg"
        plate_path = tmp / "dummy_plate.jpg"
        _write_dummy_images(veh_path, plate_path)

        try:
            existing = db.get_all_violations(limit=1)
            if not existing:
                inserted_id = db.insert_violation(
                    track_id=999,
                    violation_type="WRONG_SIDE",
                    vehicle_class="car",
                    vehicle_image_path=str(veh_path),
                    plate_image_path=str(plate_path),
                    video_source="phase3_self_test.mp4",
                    plate_number="KA01AB1234",
                    ocr_confidence=0.92,
                    plate_valid_format=True,
                )
                record = db.get_all_violations(limit=1)[0]
            else:
                record = dict(existing[0])
                record["vehicle_image_path"] = str(veh_path)
                record["plate_image_path"] = str(plate_path)

            pdf_bytes = generate_challan_pdf(record)
            assert isinstance(pdf_bytes, bytes) and len(pdf_bytes) > 500, (
                f"Unexpected PDF size: {len(pdf_bytes)}"
            )
            assert pdf_bytes.startswith(b"%PDF"), "Output bytes do not start with %PDF"

            # Verify safe handling when snapshot paths are absent
            missing_rec = dict(record)
            missing_rec["vehicle_image_path"] = str(tmp / "missing_veh.jpg")
            missing_rec["plate_image_path"] = str(tmp / "missing_plate.jpg")
            pdf_missing = generate_challan_pdf(missing_rec)
            assert pdf_missing.startswith(b"%PDF")

            print(
                f"Phase 3 PDF & DB verification PASSED "
                f"(pdf_bytes={len(pdf_bytes)}, inserted_temp_id={inserted_id})."
            )
        finally:
            if inserted_id is not None:
                db.delete_violation(inserted_id)
            db.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
