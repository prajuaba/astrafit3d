"""SQLite persistence layer for AstraFit 3D (Section 6 schema)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.config import DB_PATH

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS riders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    height_mm REAL,
    inseam_mm REAL,
    flexibility_score INTEGER DEFAULT 3,
    goal TEXT DEFAULT 'endurance',
    pain_points_json TEXT DEFAULT '[]',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS bikes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rider_id INTEGER,
    label TEXT NOT NULL,
    frame_stack_mm REAL,
    frame_reach_mm REAL,
    crank_length_mm REAL DEFAULT 170.0,
    stem_length_mm REAL DEFAULT 100.0,
    spacers_mm REAL DEFAULT 20.0,
    saddle_height_mm REAL,
    saddle_setback_mm REAL,
    wheelbase_mm REAL,
    FOREIGN KEY (rider_id) REFERENCES riders(id)
);

CREATE TABLE IF NOT EXISTS fit_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rider_id INTEGER,
    bike_id INTEGER,
    side TEXT DEFAULT 'right',
    tracking_mode TEXT DEFAULT 'HYBRID_STICKER',
    sticker_color TEXT DEFAULT 'NEON_GREEN',
    baseline_metrics_json TEXT,
    final_metrics_json TEXT,
    adjustments_json TEXT,
    recommendations_json TEXT,
    aero_cda REAL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (rider_id) REFERENCES riders(id),
    FOREIGN KEY (bike_id) REFERENCES bikes(id)
);
"""


class Database:
    """Thread-safe SQLite CRUD wrapper for riders, bikes, and fit sessions."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    # --- Riders ---
    def create_rider(
        self,
        name: str,
        height_mm: Optional[float] = 1750.0,
        inseam_mm: Optional[float] = 820.0,
        flexibility_score: int = 3,
        goal: str = "endurance",
        pain_points: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        pain_json = json.dumps(pain_points or [])
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO riders (name, height_mm, inseam_mm, flexibility_score, goal, pain_points_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (name, height_mm, inseam_mm, flexibility_score, goal, pain_json),
            )
            rider_id = cur.lastrowid
        return self.get_rider(rider_id)  # type: ignore[arg-type]

    def get_rider(self, rider_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM riders WHERE id = ?", (rider_id,)).fetchone()
        return self._row_to_rider(row) if row else None

    def list_riders(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM riders ORDER BY id DESC").fetchall()
        return [self._row_to_rider(r) for r in rows]

    def update_rider_intake(
        self,
        rider_id: int,
        goal: Optional[str] = None,
        flexibility_score: Optional[int] = None,
        pain_points: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        rider = self.get_rider(rider_id)
        if not rider:
            return None
        new_goal = goal if goal is not None else rider["goal"]
        new_flex = flexibility_score if flexibility_score is not None else rider["flexibility_score"]
        new_pain = json.dumps(pain_points if pain_points is not None else rider["pain_points"])
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE riders SET goal = ?, flexibility_score = ?, pain_points_json = ?
                WHERE id = ?
                """,
                (new_goal, new_flex, new_pain, rider_id),
            )
        return self.get_rider(rider_id)

    @staticmethod
    def _row_to_rider(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "name": row["name"],
            "height_mm": row["height_mm"],
            "inseam_mm": row["inseam_mm"],
            "flexibility_score": row["flexibility_score"],
            "goal": row["goal"],
            "pain_points": json.loads(row["pain_points_json"] or "[]"),
            "created_at": row["created_at"],
        }

    # --- Bikes ---
    def create_bike(
        self,
        rider_id: int,
        label: str,
        frame_stack_mm: Optional[float] = 575.0,
        frame_reach_mm: Optional[float] = 382.0,
        crank_length_mm: float = 170.0,
        stem_length_mm: float = 100.0,
        spacers_mm: float = 20.0,
        saddle_height_mm: Optional[float] = None,
        saddle_setback_mm: Optional[float] = None,
        wheelbase_mm: Optional[float] = None,
    ) -> Dict[str, Any]:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO bikes (
                    rider_id, label, frame_stack_mm, frame_reach_mm,
                    crank_length_mm, stem_length_mm, spacers_mm,
                    saddle_height_mm, saddle_setback_mm, wheelbase_mm
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rider_id,
                    label,
                    frame_stack_mm,
                    frame_reach_mm,
                    crank_length_mm,
                    stem_length_mm,
                    spacers_mm,
                    saddle_height_mm,
                    saddle_setback_mm,
                    wheelbase_mm,
                ),
            )
            bike_id = cur.lastrowid
        return self.get_bike(bike_id)  # type: ignore[arg-type]

    def get_bike(self, bike_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM bikes WHERE id = ?", (bike_id,)).fetchone()
        return dict(row) if row else None

    def list_bikes(self, rider_id: Optional[int] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if rider_id is not None:
                rows = conn.execute(
                    "SELECT * FROM bikes WHERE rider_id = ? ORDER BY id DESC",
                    (rider_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM bikes ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]

    def update_bike_measurements(
        self,
        bike_id: int,
        saddle_height_mm: Optional[float] = None,
        saddle_setback_mm: Optional[float] = None,
        frame_stack_mm: Optional[float] = None,
        frame_reach_mm: Optional[float] = None,
        wheelbase_mm: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        bike = self.get_bike(bike_id)
        if not bike:
            return None
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE bikes
                SET saddle_height_mm = COALESCE(?, saddle_height_mm),
                    saddle_setback_mm = COALESCE(?, saddle_setback_mm),
                    frame_stack_mm = COALESCE(?, frame_stack_mm),
                    frame_reach_mm = COALESCE(?, frame_reach_mm),
                    wheelbase_mm = COALESCE(?, wheelbase_mm)
                WHERE id = ?
                """,
                (
                    saddle_height_mm,
                    saddle_setback_mm,
                    frame_stack_mm,
                    frame_reach_mm,
                    wheelbase_mm,
                    bike_id,
                ),
            )
        return self.get_bike(bike_id)

    # --- Fit Sessions ---
    def create_session(
        self,
        rider_id: Optional[int] = None,
        bike_id: Optional[int] = None,
        side: str = "right",
        tracking_mode: str = "HYBRID_STICKER",
        sticker_color: str = "NEON_GREEN",
        baseline_metrics: Optional[Dict[str, Any]] = None,
        final_metrics: Optional[Dict[str, Any]] = None,
        adjustments: Optional[Dict[str, Any]] = None,
        recommendations: Optional[List[str]] = None,
        aero_cda: Optional[float] = None,
    ) -> Dict[str, Any]:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO fit_sessions (
                    rider_id, bike_id, side, tracking_mode, sticker_color,
                    baseline_metrics_json, final_metrics_json,
                    adjustments_json, recommendations_json, aero_cda
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rider_id,
                    bike_id,
                    side,
                    tracking_mode,
                    sticker_color,
                    json.dumps(baseline_metrics) if baseline_metrics is not None else None,
                    json.dumps(final_metrics) if final_metrics is not None else None,
                    json.dumps(adjustments) if adjustments is not None else None,
                    json.dumps(recommendations) if recommendations is not None else None,
                    aero_cda,
                ),
            )
            session_id = cur.lastrowid
        return self.get_session(session_id)  # type: ignore[arg-type]

    def update_session(
        self,
        session_id: int,
        baseline_metrics: Optional[Dict[str, Any]] = None,
        final_metrics: Optional[Dict[str, Any]] = None,
        adjustments: Optional[Dict[str, Any]] = None,
        recommendations: Optional[List[str]] = None,
        aero_cda: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        existing = self.get_session(session_id)
        if not existing:
            return None
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE fit_sessions
                SET baseline_metrics_json = COALESCE(?, baseline_metrics_json),
                    final_metrics_json = COALESCE(?, final_metrics_json),
                    adjustments_json = COALESCE(?, adjustments_json),
                    recommendations_json = COALESCE(?, recommendations_json),
                    aero_cda = COALESCE(?, aero_cda)
                WHERE id = ?
                """,
                (
                    json.dumps(baseline_metrics) if baseline_metrics is not None else None,
                    json.dumps(final_metrics) if final_metrics is not None else None,
                    json.dumps(adjustments) if adjustments is not None else None,
                    json.dumps(recommendations) if recommendations is not None else None,
                    aero_cda,
                    session_id,
                ),
            )
        return self.get_session(session_id)

    def get_session(self, session_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM fit_sessions WHERE id = ?", (session_id,)
            ).fetchone()
        return self._row_to_session(row) if row else None

    def list_sessions(self, rider_id: Optional[int] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if rider_id is not None:
                rows = conn.execute(
                    "SELECT * FROM fit_sessions WHERE rider_id = ? ORDER BY id DESC",
                    (rider_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM fit_sessions ORDER BY id DESC").fetchall()
        return [self._row_to_session(r) for r in rows]

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "rider_id": row["rider_id"],
            "bike_id": row["bike_id"],
            "side": row["side"],
            "tracking_mode": row["tracking_mode"],
            "sticker_color": row["sticker_color"],
            "baseline_metrics": json.loads(row["baseline_metrics_json"])
            if row["baseline_metrics_json"]
            else None,
            "final_metrics": json.loads(row["final_metrics_json"])
            if row["final_metrics_json"]
            else None,
            "adjustments": json.loads(row["adjustments_json"])
            if row["adjustments_json"]
            else None,
            "recommendations": json.loads(row["recommendations_json"])
            if row["recommendations_json"]
            else None,
            "aero_cda": row["aero_cda"],
            "created_at": row["created_at"],
        }
