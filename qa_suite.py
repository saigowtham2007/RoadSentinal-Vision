"""Comprehensive Automated QA & Security Test Suite for RoadSentinel Vision."""

from __future__ import annotations

import io
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
import torch

from alpr.plate_recognizer import (
    LicensePlateRecognizer,
    compute_sharpness,
    correct_indian_plate,
    validate_indian_plate,
)
from dashboard.challan_generator import generate_challan_pdf
from detector.heatmap import CongestionHeatmap
from detector.violation_engine import TrafficViolationDetector, render_roi_preview
from security_utils import (
    MAX_UPLOAD_BYTES,
    escape_html,
    safe_resolve_evidence_path,
    safe_resolve_path,
    validate_and_save_video_upload,
    validate_video_bytes,
)
from storage.database import ViolationDatabase


class FakeBoxes:
    """Minimal Ultralytics Boxes test stub."""

    def __init__(self, rows: list[list[float]]) -> None:
        arr = np.array(rows, dtype=np.float32)
        self.xyxy = torch.tensor(arr[:, :4])
        self.conf = torch.tensor(arr[:, 4])
        self.cls = torch.tensor(arr[:, 5])
        self.id = torch.tensor(arr[:, 6])

    def __len__(self) -> int:
        return len(self.xyxy)


class FakeUpload:
    """Minimal Streamlit UploadedFile test stub."""

    def __init__(self, name: str, payload: bytes) -> None:
        self.name = name
        self._buf = memoryview(payload)

    def getbuffer(self) -> memoryview:
        return self._buf


class RuleEngineAndALPRTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_all_four_violation_rules_and_duplicate_suppression(self) -> None:
        ev_dir = self.tmp_dir / "evidence"
        det = TrafficViolationDetector(
            model_path="yolo11n.pt",
            config_path="config/zones.json",
            evidence_dir=ev_dir,
            enable_async_alpr=False,
        )
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        all_events = []

        for f in range(25):
            y_wrong = 150 + f * 5
            rows = [
                [500, 300, 560, 380, 0.9, 3, 10],   # motorcycle #10
                [505, 275, 525, 295, 0.9, 80, 11],  # no_helmet inside upper moto box
                [500, 275, 525, 340, 0.9, 0, 12],   # rider 1
                [520, 275, 545, 340, 0.9, 0, 13],   # rider 2
                [535, 275, 560, 340, 0.9, 0, 14],   # rider 3
                [320, y_wrong, 380, y_wrong + 50, 0.9, 2, 20],  # wrong-side car #20
                [80, 350, 180, 420, 0.9, 2, 30],    # parked car #30
            ]
            det.model = SimpleNamespace(
                names={0: "person", 2: "car", 3: "motorcycle", 80: "no_helmet"},
                track=lambda *a, _r=rows, **kw: [SimpleNamespace(boxes=FakeBoxes(_r))],
            )
            _, _, evts = det.process_frame(blank, timestamp_sec=float(f), frame_idx=f)
            all_events.extend(evts)

        types = [e["violation_type"] for e in all_events]
        # Exactly 1 logged event per (track_id, violation_type) across all 25 frames
        self.assertEqual(len(all_events), 4)
        self.assertEqual(
            set(types),
            {"NO_HELMET", "TRIPLE_RIDING", "WRONG_SIDE", "ILLEGAL_PARKING"},
        )
        self.assertEqual(len(det.logged_violations), 4)

    def test_laplacian_sharpness_ranking(self) -> None:
        sharp_img = np.full((80, 240, 3), 240, dtype=np.uint8)
        cv2.putText(sharp_img, "KA01AB1234", (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (10, 10, 10), 3)
        blurry_img = cv2.GaussianBlur(sharp_img, (15, 15), 5.0)

        s_sharp = compute_sharpness(sharp_img)
        s_blur = compute_sharpness(blurry_img)
        self.assertGreater(s_sharp, s_blur)

        rec = LicensePlateRecognizer(gpu=False)
        rec.update_best_crop(42, blurry_img)
        best = rec.update_best_crop(42, sharp_img)
        self.assertTrue(np.array_equal(best, sharp_img))

        # Subsequent blurrier frame must NOT overwrite sharper cached crop
        best_after = rec.update_best_crop(42, blurry_img)
        self.assertTrue(np.array_equal(best_after, sharp_img))

    def test_indian_plate_regex_and_ocr_correction(self) -> None:
        self.assertTrue(validate_indian_plate("KA01AB1234"))
        self.assertTrue(validate_indian_plate("22BH1234AA"))
        self.assertFalse(validate_indian_plate("INVALID99"))

        plate1, ok1 = correct_indian_plate("KA O1 AB 1234")
        self.assertEqual((plate1, ok1), ("KA01AB1234", True))

        plate2, ok2 = correct_indian_plate("22BH1234AA")
        self.assertEqual((plate2, ok2), ("22BH1234AA", True))

        plate3, ok3 = correct_indian_plate("K401AB1Z34")
        self.assertTrue(validate_indian_plate(plate3) or not ok3)

    def test_heatmap_and_roi_preview(self) -> None:
        hm = CongestionHeatmap(frame_shape=(100, 100))
        hm.update((100, 100), [([10, 10, 30, 30], True), ([50, 50, 70, 70], False)])
        self.assertAlmostEqual(float(hm.grid[20, 20]), 3.0)
        self.assertAlmostEqual(float(hm.grid[60, 60]), 1.0)
        overlay = hm.render_overlay(np.zeros((100, 100, 3), dtype=np.uint8), alpha=0.5, colormap=cv2.COLORMAP_TURBO)
        self.assertEqual(overlay.shape, (100, 100, 3))

        roi = render_roi_preview(
            np.zeros((480, 640, 3), dtype=np.uint8),
            {
                "no_parking_polygons": [[[40, 320], [260, 320], [260, 460], [40, 460]]],
                "lane_zones": [{"name": "north", "polygon": [[280, 120], [450, 120], [450, 460], [280, 460]], "expected_vector": [0, -1]}],
            },
        )
        self.assertEqual(roi.shape, (480, 640, 3))
        self.assertGreater(int(roi.sum()), 0)


class SecurityHardeningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_path_traversal_blocked(self) -> None:
        base = self.tmp_dir / "evidence"
        base.mkdir(parents=True, exist_ok=True)

        abs_blocked = str(Path(os.sep) / "restricted" / "win.ini")
        for evil in ("../../etc/passwd", r"..\Windows\win.ini", "/etc/passwd", abs_blocked, ""):
            with self.assertRaises(ValueError):
                safe_resolve_path(base, evil)
            with self.assertRaises(ValueError):
                safe_resolve_evidence_path(evil, base_dir=base)

        valid_file = base / "veh_1_WRONG_SIDE.jpg"
        valid_file.write_bytes(b"test")
        resolved = safe_resolve_path(base, "veh_1_WRONG_SIDE.jpg")
        self.assertEqual(resolved, valid_file.resolve())

    def test_upload_magic_bytes_extension_and_uuid_renaming(self) -> None:
        # Reject executable/random payload disguised as .mp4
        fake_exe = FakeUpload("../../evil.mp4", b"MZ\x90\x00\x03\x00\x00\x00random_payload")
        with self.assertRaises(ValueError):
            validate_and_save_video_upload(fake_exe, self.tmp_dir)

        # Reject disallowed extension even with valid ftyp bytes
        with self.assertRaises(ValueError):
            validate_video_bytes("payload.exe", b"\x00\x00\x00\x18ftypmp42", 1024)

        # Reject oversized file > 200 MB
        with self.assertRaises(ValueError):
            validate_video_bytes("huge.mp4", b"\x00\x00\x00\x18ftypmp42", MAX_UPLOAD_BYTES + 1)

        # Valid MP4 magic bytes with path traversal filename -> saved strictly with UUID name
        valid_mp4 = FakeUpload("../../traversal_attempt.mp4", b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00")
        saved = validate_and_save_video_upload(valid_mp4, self.tmp_dir)
        self.assertTrue(saved.is_file())
        self.assertTrue(saved.name.startswith("upload_"))
        self.assertTrue(saved.name.endswith(".mp4"))
        self.assertEqual(saved.parent.resolve(), self.tmp_dir.resolve())

        # Valid AVI and MKV headers pass
        self.assertEqual(validate_video_bytes("clip.avi", b"RIFF\x00\x00\x00\x00AVI ", 100), ".avi")
        self.assertEqual(validate_video_bytes("clip.mkv", b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01\x42\xf7\x81", 100), ".mkv")

    def test_sql_injection_and_xss_prevention(self) -> None:
        db = ViolationDatabase(self.tmp_dir / "qa.db")
        try:
            sqli_plate = "KA01' OR '1'='1'; DROP TABLE violations; --"
            xss_source = "<script>alert(1)</script>.mp4"
            rec_id = db.insert_violation(
                track_id=101,
                violation_type="WRONG_SIDE",
                vehicle_class="car",
                vehicle_image_path=str(self.tmp_dir / "v.jpg"),
                plate_image_path=str(self.tmp_dir / "p.jpg"),
                video_source=xss_source,
                plate_number=sqli_plate,
                ocr_confidence=0.88,
                plate_valid_format=False,
            )
            self.assertGreater(rec_id, 0)

            # Querying with SQLi filter returns 0 rows and never crashes or drops table
            sqli_filter = db.get_all_violations(violation_type="' OR 1=1 --")
            self.assertEqual(sqli_filter, [])

            rows = db.get_all_violations()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["plate_number"], sqli_plate)
            self.assertEqual(rows[0]["video_source"], xss_source)

            escaped = escape_html(rows[0]["video_source"])
            self.assertNotIn("<script>", escaped)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", escaped)

            pdf_bytes = generate_challan_pdf(rows[0], allowed_base_dir=self.tmp_dir)
            self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        finally:
            db.close()


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
