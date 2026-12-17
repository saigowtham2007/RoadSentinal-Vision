"""Thread-safe SQLite evidence database for RoadSentinel Vision."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import threading
from typing import Any, Dict, List, Optional


class ViolationDatabase:
    """Thread-safe SQLite persistence layer for traffic violation records."""

    def __init__(self, db_path: str | Path = "outputs/violations.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS violations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    violation_type TEXT NOT NULL,
                    vehicle_class TEXT NOT NULL,
                    plate_number TEXT NOT NULL DEFAULT 'UNREADABLE',
                    ocr_confidence REAL NOT NULL DEFAULT 0.0,
                    plate_valid_format INTEGER NOT NULL DEFAULT 0,
                    vehicle_image_path TEXT NOT NULL,
                    plate_image_path TEXT NOT NULL,
                    video_source TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def insert_violation(
        self,
        track_id: int,
        violation_type: str,
        vehicle_class: str,
        vehicle_image_path: str,
        plate_image_path: str,
        video_source: str,
        plate_number: str = "UNREADABLE",
        ocr_confidence: float = 0.0,
        plate_valid_format: bool | int = False,
        timestamp: Optional[str] = None,
    ) -> int:
        """Insert a violation event and return its auto-incremented row id."""
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        plate = plate_number.strip() if plate_number and plate_number.strip() else "UNREADABLE"
        valid_int = 1 if plate_valid_format else 0

        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO violations (
                    timestamp,
                    track_id,
                    violation_type,
                    vehicle_class,
                    plate_number,
                    ocr_confidence,
                    plate_valid_format,
                    vehicle_image_path,
                    plate_image_path,
                    video_source
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    int(track_id),
                    str(violation_type),
                    str(vehicle_class),
                    plate,
                    float(ocr_confidence),
                    valid_int,
                    str(vehicle_image_path),
                    str(plate_image_path),
                    str(video_source),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def get_all_violations(
        self,
        violation_type: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Query violation records ordered newest-first."""
        with self._lock:
            if violation_type:
                rows = self._conn.execute(
                    """
                    SELECT * FROM violations
                    WHERE violation_type = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (violation_type, int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM violations
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
        return [dict(row) for row in rows]

    def get_summary_stats(self) -> Dict[str, int]:
        """Return total violation counts grouped by violation type."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT violation_type, COUNT(*) AS total_count
                FROM violations
                GROUP BY violation_type
                """
            ).fetchall()
        return {str(row["violation_type"]): int(row["total_count"]) for row in rows}

    def update_plate_verification(
        self,
        record_id: int,
        plate_number: str,
        plate_valid_format: bool = True,
    ) -> None:
        """Update and confirm an extracted plate number using parameterized SQL."""
        clean_plate = plate_number.strip().upper() if plate_number and plate_number.strip() else "UNREADABLE"
        valid_int = 1 if plate_valid_format else 0
        with self._lock:
            self._conn.execute(
                """
                UPDATE violations
                SET plate_number = ?, plate_valid_format = ?
                WHERE id = ?
                """,
                (clean_plate, valid_int, int(record_id)),
            )
            self._conn.commit()

    def delete_violation(self, record_id: int) -> None:
        """Delete a single violation record by primary key ID."""
        with self._lock:
            self._conn.execute(
                "DELETE FROM violations WHERE id = ?",
                (int(record_id),),
            )
            self._conn.commit()

    def clear_violations(self) -> None:
        """Remove all logged violation records from the database."""
        with self._lock:
            self._conn.execute("DELETE FROM violations")
            self._conn.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()
