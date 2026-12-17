"""Congestion heatmap accumulator for RoadSentinel Vision."""

from __future__ import annotations

from typing import Any, Mapping, Sequence, Tuple, Union

import cv2
import numpy as np


VehicleInput = Union[
    Tuple[Sequence[float], bool],
    Mapping[str, Any],
]


class CongestionHeatmap:
    """Maintains and renders a spatial congestion heatmap over video frames.

    Stationary vehicles are weighted higher (default 3.0x) than moving vehicles
    so prolonged lane blockages and illegal parking stand out clearly.
    """

    def __init__(
        self,
        frame_shape: Tuple[int, int] | None = None,
        stationary_weight: float = 3.0,
        moving_weight: float = 1.0,
        decay: float = 1.0,
    ) -> None:
        self.stationary_weight = float(stationary_weight)
        self.moving_weight = float(moving_weight)
        self.decay = float(decay)
        self.grid: np.ndarray | None = None
        if frame_shape is not None:
            self._ensure_grid(int(frame_shape[0]), int(frame_shape[1]))

    def _ensure_grid(self, height: int, width: int) -> None:
        if (
            self.grid is None
            or self.grid.shape[0] != height
            or self.grid.shape[1] != width
        ):
            self.grid = np.zeros((height, width), dtype=np.float32)

    def reset(self) -> None:
        """Clear accumulated congestion values."""
        if self.grid is not None:
            self.grid.fill(0.0)

    def update(
        self,
        frame_shape: Tuple[int, ...],
        vehicles: Sequence[VehicleInput],
    ) -> None:
        """Accumulate vehicle bounding-box occupancy into the float32 grid."""
        height, width = int(frame_shape[0]), int(frame_shape[1])
        self._ensure_grid(height, width)
        assert self.grid is not None

        if self.decay < 1.0:
            self.grid *= np.float32(self.decay)

        for item in vehicles:
            if isinstance(item, Mapping):
                bbox = item["bbox"]
                is_stationary = bool(item.get("is_stationary", False))
            else:
                bbox, is_stationary = item

            x1 = max(0, min(width, int(round(bbox[0]))))
            y1 = max(0, min(height, int(round(bbox[1]))))
            x2 = max(0, min(width, int(round(bbox[2]))))
            y2 = max(0, min(height, int(round(bbox[3]))))

            if x2 <= x1 or y2 <= y1:
                continue

            weight = self.stationary_weight if is_stationary else self.moving_weight
            self.grid[y1:y2, x1:x2] += np.float32(weight)

    def render_overlay(
        self,
        frame: np.ndarray,
        alpha: float = 0.45,
        colormap: int = cv2.COLORMAP_JET,
    ) -> np.ndarray:
        """Render the accumulated congestion heatmap onto a copy of ``frame``."""
        height, width = frame.shape[:2]
        self._ensure_grid(height, width)
        assert self.grid is not None

        if float(self.grid.max()) <= 0.0:
            return frame.copy()

        smoothed = cv2.GaussianBlur(self.grid, (0, 0), sigmaX=7.0, sigmaY=7.0)
        max_val = float(smoothed.max())
        if max_val <= 0.0:
            return frame.copy()

        normalized = np.clip((smoothed / max_val) * 255.0, 0.0, 255.0).astype(np.uint8)
        colored = cv2.applyColorMap(normalized, colormap)

        alpha = float(np.clip(alpha, 0.0, 1.0))
        blended = cv2.addWeighted(frame, 1.0 - alpha, colored, alpha, 0)

        output = frame.copy()
        active_mask = normalized > 0
        output[active_mask] = blended[active_mask]
        return output
