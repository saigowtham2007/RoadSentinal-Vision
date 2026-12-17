"""License plate extraction, OpenCV preprocessing, and Indian OCR post-processing."""

from __future__ import annotations

import re
import threading
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import easyocr
import numpy as np
import torch


INDIAN_STANDARD_PLATE_RE = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$")
INDIAN_BH_PLATE_RE = re.compile(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$")

DIGIT_TO_LETTER: Dict[str, str] = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "5": "S",
    "6": "G",
    "8": "B",
}

LETTER_TO_DIGIT: Dict[str, str] = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "B": "8",
}


def compute_sharpness(crop: np.ndarray) -> float:
    """Compute focus/sharpness score using variance of the Laplacian."""
    if crop is None or crop.size == 0:
        return 0.0
    gray = (
        cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if crop.ndim == 3 and crop.shape[2] >= 3
        else crop
    )
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _to_letters(text: str) -> str:
    return "".join(DIGIT_TO_LETTER.get(ch, ch) for ch in text)


def _to_digits(text: str) -> str:
    return "".join(LETTER_TO_DIGIT.get(ch, ch) for ch in text)


def validate_indian_plate(plate_text: str) -> bool:
    """Return True if ``plate_text`` matches standard or BH Indian plate formats."""
    return bool(
        INDIAN_STANDARD_PLATE_RE.match(plate_text)
        or INDIAN_BH_PLATE_RE.match(plate_text)
    )


def correct_indian_plate(raw_text: str) -> Tuple[str, bool]:
    """Strip noise and apply position-aware OCR correction for Indian plates."""
    cleaned = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
    if not cleaned:
        return "UNREADABLE", False

    if validate_indian_plate(cleaned):
        return cleaned, True

    length = len(cleaned)

    # Check Bharat (BH) series: YY BH NNNN XX (9 or 10 chars)
    if length in (9, 10):
        bh_candidate = (
            _to_digits(cleaned[:2])
            + _to_letters(cleaned[2:4])
            + _to_digits(cleaned[4:8])
            + _to_letters(cleaned[8:])
        )
        if INDIAN_BH_PLATE_RE.match(bh_candidate):
            return bh_candidate, True

    # Check standard format: SS RR S..S NNNN (8 to 11 chars)
    if 8 <= length <= 11:
        state_part = _to_letters(cleaned[:2])
        tail_digits = _to_digits(cleaned[-4:])
        middle = cleaned[2:-4]

        for rto_len in (2, 1):
            series_len = len(middle) - rto_len
            if 1 <= series_len <= 3:
                rto_part = _to_digits(middle[:rto_len])
                series_part = _to_letters(middle[rto_len:])
                candidate = state_part + rto_part + series_part + tail_digits
                if INDIAN_STANDARD_PLATE_RE.match(candidate):
                    return candidate, True

    return cleaned, False


class LicensePlateRecognizer:
    """Extracts, preprocesses, and recognizes vehicle license plates using EasyOCR."""

    ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

    def __init__(self, gpu: Optional[bool] = None) -> None:
        use_gpu = bool(torch.cuda.is_available()) if gpu is None else bool(gpu)
        self.reader = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)
        self._best_crops: Dict[int, Tuple[float, np.ndarray]] = {}
        self._cache_lock = threading.Lock()
        self._ocr_lock = threading.Lock()

    @staticmethod
    def compute_sharpness(crop: np.ndarray) -> float:
        """Compute Laplacian variance sharpness score for a plate crop."""
        return compute_sharpness(crop)

    def update_best_crop(self, track_id: int, crop: np.ndarray) -> np.ndarray:
        """Cache and return the sharpest plate crop observed so far for ``track_id``."""
        if crop is None or crop.size == 0:
            return crop
        score = compute_sharpness(crop)
        with self._cache_lock:
            existing = self._best_crops.get(track_id)
            if existing is None or score > existing[0]:
                stored = crop.copy()
                self._best_crops[track_id] = (score, stored)
                return stored
            return existing[1]

    def get_best_crop(self, track_id: int) -> Optional[np.ndarray]:
        """Return the cached sharpest crop for ``track_id`` if present."""
        with self._cache_lock:
            item = self._best_crops.get(track_id)
            return item[1].copy() if item is not None else None

    def clear_track(self, track_id: int) -> None:
        """Remove cached crops for a finished track."""
        with self._cache_lock:
            self._best_crops.pop(track_id, None)

    @staticmethod
    def extract_plate_crop(
        frame: np.ndarray,
        vehicle_bbox: Sequence[float],
        plate_boxes: Sequence[Sequence[float]] = (),
    ) -> np.ndarray:
        """Crop dedicated ``license_plate`` box if inside vehicle, else lower-center fallback."""
        h_img, w_img = frame.shape[:2]
        vx1, vy1, vx2, vy2 = [float(v) for v in vehicle_bbox]
        vw = max(1.0, vx2 - vx1)
        vh = max(1.0, vy2 - vy1)

        best_plate: Optional[Sequence[float]] = None
        best_inter = 0.0
        for pbox in plate_boxes:
            px1, py1, px2, py2 = [float(v) for v in pbox]
            pcx = 0.5 * (px1 + px2)
            pcy = 0.5 * (py1 + py2)
            inter_w = max(0.0, min(vx2, px2) - max(vx1, px1))
            inter_h = max(0.0, min(vy2, py2) - max(vy1, py1))
            inter = inter_w * inter_h
            center_inside = vx1 <= pcx <= vx2 and vy1 <= pcy <= vy2
            if (center_inside or inter > 0.0) and inter >= best_inter:
                best_inter = inter
                best_plate = pbox

        if best_plate is not None:
            x1 = max(0, min(w_img, int(round(best_plate[0]))))
            y1 = max(0, min(h_img, int(round(best_plate[1]))))
            x2 = max(0, min(w_img, int(round(best_plate[2]))))
            y2 = max(0, min(h_img, int(round(best_plate[3]))))
        else:
            # Smart fallback: bottom 40% height, middle 60% width of vehicle bbox
            x1 = max(0, min(w_img, int(round(vx1 + 0.20 * vw))))
            x2 = max(0, min(w_img, int(round(vx1 + 0.80 * vw))))
            y1 = max(0, min(h_img, int(round(vy1 + 0.60 * vh))))
            y2 = max(0, min(h_img, int(round(vy2))))

        if x2 <= x1 or y2 <= y1:
            fx1 = max(0, min(w_img, int(round(vx1))))
            fy1 = max(0, min(h_img, int(round(vy1))))
            fx2 = max(0, min(w_img, int(round(vx2))))
            fy2 = max(0, min(h_img, int(round(vy2))))
            if fx2 > fx1 and fy2 > fy1:
                return frame[fy1:fy2, fx1:fx2].copy()
            return frame.copy()

        return frame[y1:y2, x1:x2].copy()

    @staticmethod
    def preprocess_plate(plate_crop: np.ndarray) -> np.ndarray:
        """Upscale 2.5x, convert to grayscale, apply CLAHE and bilateral filter."""
        if plate_crop is None or plate_crop.size == 0:
            return np.zeros((32, 64), dtype=np.uint8)

        upscaled = cv2.resize(
            plate_crop,
            dsize=None,
            fx=2.5,
            fy=2.5,
            interpolation=cv2.INTER_CUBIC,
        )
        gray = (
            cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
            if upscaled.ndim == 3 and upscaled.shape[2] >= 3
            else upscaled
        )
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        filtered = cv2.bilateralFilter(enhanced, d=5, sigmaColor=50, sigmaSpace=50)
        return filtered

    def recognize(
        self,
        plate_crop: np.ndarray,
        preprocessed: Optional[np.ndarray] = None,
    ) -> Tuple[str, float, bool]:
        """Run EasyOCR and Indian plate post-processing.

        Returns:
            (plate_text, confidence, is_valid_format)
        """
        if plate_crop is None or plate_crop.size == 0:
            return "UNREADABLE", 0.0, False

        proc = (
            preprocessed
            if preprocessed is not None
            else self.preprocess_plate(plate_crop)
        )
        with self._ocr_lock:
            results = self.reader.readtext(proc, allowlist=self.ALLOWLIST)

        if not results:
            return "UNREADABLE", 0.0, False

        # Sort detected segments left-to-right by bounding box x-coordinate
        sorted_res = sorted(
            results,
            key=lambda item: min(pt[0] for pt in item[0]) if item[0] else 0.0,
        )

        texts: List[str] = []
        weighted_conf_sum = 0.0
        total_chars = 0
        for _bbox, txt, conf in sorted_res:
            clean_seg = re.sub(r"[^A-Z0-9]", "", str(txt).upper())
            if clean_seg:
                texts.append(clean_seg)
                weighted_conf_sum += float(conf) * len(clean_seg)
                total_chars += len(clean_seg)

        if not texts or total_chars == 0:
            return "UNREADABLE", 0.0, False

        avg_conf = float(weighted_conf_sum / total_chars)
        combined = "".join(texts)
        plate_text, is_valid = correct_indian_plate(combined)
        return plate_text, round(avg_conf, 4), is_valid
