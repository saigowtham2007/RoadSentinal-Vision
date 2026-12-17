"""Phase 2 self-test verifying ALPR OCR, Indian plate validation, and main_phase2.py."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np

from alpr.plate_recognizer import LicensePlateRecognizer
from storage.database import ViolationDatabase


def make_synthetic_plate(text: str = "KA01AB1234") -> np.ndarray:
    """Create a crisp synthetic Indian license plate image."""
    img = np.full((110, 420, 3), 245, dtype=np.uint8)
    cv2.rectangle(img, (6, 6), (414, 104), (30, 30, 30), 3)
    cv2.putText(
        img,
        text,
        (24, 76),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.75,
        (15, 15, 15),
        4,
        cv2.LINE_AA,
    )
    return img


def make_synthetic_video(path: Path, frames: int = 45, fps: float = 30.0) -> None:
    """Write a short synthetic traffic video using OpenCV drawing primitives."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (640, 480),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create synthetic video at {path}")
    try:
        for idx in range(frames):
            frame = np.full((480, 640, 3), 50, dtype=np.uint8)
            cv2.line(frame, (280, 0), (280, 480), (220, 220, 220), 2)
            y = max(40, 380 - idx * 5)
            cv2.rectangle(frame, (310, y), (390, y + 65), (180, 70, 40), -1)
            cv2.rectangle(frame, (80, 340), (190, 415), (40, 140, 200), -1)
            writer.write(frame)
    finally:
        writer.release()


def test_alpr_synthetic_plate() -> None:
    recognizer = LicensePlateRecognizer(gpu=False)
    plate_img = make_synthetic_plate("KA01AB1234")
    sharpness = recognizer.compute_sharpness(plate_img)
    assert sharpness > 0.0, f"Expected positive sharpness, got {sharpness}"

    plate_text, confidence, is_valid = recognizer.recognize(plate_img)
    print(
        f"[ALPR TEST] text={plate_text!r} confidence={confidence:.4f} "
        f"is_valid_format={is_valid} sharpness={sharpness:.2f}"
    )
    assert plate_text == "KA01AB1234", f"Expected 'KA01AB1234', got {plate_text!r}"
    assert is_valid is True, f"Expected is_valid_format=True, got {is_valid}"


def test_end_to_end_cli() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        video_path = tmp / "synthetic_phase2_test.mp4"
        output_video = tmp / "annotated_phase2_test.mp4"
        make_synthetic_video(video_path)

        cmd = [
            sys.executable,
            "main_phase2.py",
            "--source",
            str(video_path),
            "--output",
            str(output_video),
        ]
        result = subprocess.run(cmd, check=False)
        assert result.returncode == 0, f"main_phase2.py exited with {result.returncode}"
        assert output_video.exists() and output_video.stat().st_size > 0

        db_path = Path("outputs/violations.db")
        heatmap_path = Path("outputs/latest_heatmap.jpg")
        assert db_path.exists(), "outputs/violations.db was not created"
        assert heatmap_path.exists() and heatmap_path.stat().st_size > 0, (
            "outputs/latest_heatmap.jpg was not created"
        )

        db = ViolationDatabase(db_path)
        try:
            rows = db.get_all_violations(limit=10)
            stats = db.get_summary_stats()
            print(f"[DB TEST] rows={len(rows)} stats={stats}")
        finally:
            db.close()


def main() -> int:
    test_alpr_synthetic_plate()
    test_end_to_end_cli()
    print("Phase 2 self-test PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
