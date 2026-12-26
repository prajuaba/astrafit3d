"""Pydantic schemas for AstraFit 3D REST & WebSocket API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    rgb_ok: bool
    depth_ok: bool
    fps: float
    frame_drops: int = 0
    median_depth_mm: float
    distance_status: Literal["GREEN", "AMBER", "RED"]
    simulation_mode: bool
    tracking_mode: str
    sticker_color: str
    depth_mask_enabled: bool
    camera_warning: Optional[str] = None


class CameraConfigRequest(BaseModel):
    rgb_index: Optional[int] = Field(default=None, ge=0, le=10)
    z_min: Optional[int] = Field(default=None, ge=300, le=5000)
    z_max: Optional[int] = Field(default=None, ge=500, le=8000)
    depth_mask_enabled: Optional[bool] = None
    mode: Optional[Literal["MARKERLESS", "HYBRID_STICKER"]] = None
    sticker_color: Optional[Literal["NEON_GREEN", "NEON_PINK", "NEON_ORANGE"]] = None
    sim_side: Optional[Literal["right", "left"]] = None
    sim_saddle_delta_mm: Optional[float] = Field(default=None, ge=-60.0, le=60.0)
    sim_reach_delta_mm: Optional[float] = Field(default=None, ge=-60.0, le=60.0)
    sim_stack_delta_mm: Optional[float] = Field(default=None, ge=-60.0, le=60.0)
    sim_static_mode: Optional[bool] = None


class CameraConfigResponse(BaseModel):
    rgb_index: int
    z_min: int
    z_max: int
    depth_mask_enabled: bool
    mode: str
    sticker_color: str
    simulation_mode: bool
    sim_side: str


class CalibrationClick(BaseModel):
    name: Literal[
        "bb",
        "saddle",
        "handlebar",
        "front_axle",
        "rear_axle",
    ]
    u: float = Field(ge=0.0, le=1920.0)
    v: float = Field(ge=0.0, le=1080.0)


class BikeMeasureRequest(BaseModel):
    clicks: List[CalibrationClick]
    known_wheelbase_mm: Optional[float] = Field(
        default=None,
        description="Optional fallback known wheelbase in mm if depth on thin tubes returns 0 mm",
    )
    bike_id: Optional[int] = None


class BikeMeasureResponse(BaseModel):
    saddle_height_mm: Optional[float] = None
    saddle_setback_mm: Optional[float] = None
    stack_mm: Optional[float] = None
    reach_mm: Optional[float] = None
    wheelbase_mm: Optional[float] = None
    used_2d_fallback: bool = False
    scale_mm_per_px: Optional[float] = None
    points_3d: Dict[str, List[float]] = Field(default_factory=dict)


class CheckerboardCaptureResponse(BaseModel):
    captured_pairs: int
    target_pairs: int
    board_detected: bool
    calibrated: bool
    reprojection_error: Optional[float] = None
    intrinsics: Optional[Dict[str, Any]] = None


class RiderCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    height_mm: Optional[float] = Field(default=1750.0, ge=1000.0, le=2300.0)
    inseam_mm: Optional[float] = Field(default=820.0, ge=500.0, le=1200.0)
    flexibility_score: int = Field(default=3, ge=1, le=5)
    goal: Literal["endurance", "race", "gravel", "minivelo", "rehab"] = "endurance"
    pain_points: List[str] = Field(default_factory=list)


class RiderResponse(BaseModel):
    id: int
    name: str
    height_mm: Optional[float] = None
    inseam_mm: Optional[float] = None
    flexibility_score: int = 3
    goal: str = "endurance"
    pain_points: List[str] = Field(default_factory=list)
    created_at: Optional[str] = None


class BikeCreate(BaseModel):
    rider_id: int
    label: str = Field(min_length=1, max_length=120)
    frame_stack_mm: Optional[float] = 575.0
    frame_reach_mm: Optional[float] = 382.0
    crank_length_mm: float = 170.0
    stem_length_mm: float = 100.0
    spacers_mm: float = 20.0
    saddle_height_mm: Optional[float] = None
    saddle_setback_mm: Optional[float] = None
    wheelbase_mm: Optional[float] = None


class BikeResponse(BaseModel):
    id: int
    rider_id: int
    label: str
    frame_stack_mm: Optional[float] = None
    frame_reach_mm: Optional[float] = None
    crank_length_mm: float = 170.0
    stem_length_mm: float = 100.0
    spacers_mm: float = 20.0
    saddle_height_mm: Optional[float] = None
    saddle_setback_mm: Optional[float] = None
    wheelbase_mm: Optional[float] = None


class SessionRecordRequest(BaseModel):
    duration_s: float = Field(default=15.0, ge=1.0, le=30.0)
    side: Literal["right", "left"] = "right"
    rider_id: Optional[int] = None
    bike_id: Optional[int] = None
    save_as_baseline: bool = False


class SessionRecordResponse(BaseModel):
    session_id: int
    side: str
    frames_captured: int
    frames_accepted: int
    revolutions_detected: int
    avg_cadence_rpm: float
    metrics: Dict[str, float]
    curves: Dict[str, List[float]]
    crank_angles_deg: List[float]
    aero_cda: float
    aero_power_delta_w: float
    baseline_saved: bool = False


class BaselineSaveRequest(BaseModel):
    session_id: Optional[int] = None
    metrics: Optional[Dict[str, float]] = None
    skeleton_2d: Optional[Dict[str, List[float]]] = None
    contact_points: Optional[Dict[str, float]] = None


class OptimizeRequest(BaseModel):
    metrics: Dict[str, float]
    pain_points: List[str] = Field(default_factory=list)
    goal: Literal["endurance", "race", "gravel", "minivelo", "rehab"] = "endurance"
    flexibility_score: int = Field(default=3, ge=1, le=5)
    session_id: Optional[int] = None


class OptimizeResponse(BaseModel):
    delta_saddle_h: float
    delta_setback: float
    delta_stem: float
    delta_spacers: float
    recommendations: List[str]
    alerts: List[Dict[str, Any]]
    aero_cda: float
    aero_power_delta_w: float
    fatigue_simulation: Dict[str, Any]


class FrameMatchResponse(BaseModel):
    target_frame: str
    frame_stack_mm: float
    frame_reach_mm: float
    eff_stack_mm: float
    eff_reach_mm: float
    spacers_mm: float
    stem_mm: float
    status: Literal["OPTIMAL", "WARNING", "OUT_OF_RANGE"]
    warnings: List[str] = Field(default_factory=list)


class SymmetryCompareRequest(BaseModel):
    right_metrics: Dict[str, float]
    left_metrics: Dict[str, float]


class SymmetryCompareResponse(BaseModel):
    knee_bdc_diff_deg: float
    wobble_diff_mm: float
    hip_diff_deg: float
    asymmetric: bool
    flags: List[str]
