"""Unit & Acceptance tests for 3D deprojection and bike baseline measurement."""

from __future__ import annotations

import numpy as np

from backend.calibration import deproject_pixel_to_3d, measure_bike_geometry, sample_median_depth_mm
from backend.camera_manager import SyntheticCyclistGenerator
from backend.config import RuntimeConfig


def test_pinhole_deprojection_and_median_depth():
    intrinsics = {"fx": 570.0, "fy": 570.0, "cx": 320.0, "cy": 240.0}
    depth = np.full((480, 640), 2000, dtype=np.uint16)
    # Inject invalid 0 mm pixels into 5x5 patch around (320, 240)
    depth[238:240, 318:320] = 0
    z = sample_median_depth_mm(depth, 320, 240, patch_size=5)
    assert z == 2000.0

    x, y, z3 = deproject_pixel_to_3d(320.0, 240.0, z, intrinsics)
    assert abs(x) < 1e-6 and abs(y) < 1e-6 and z3 == 2000.0


def test_acceptance_wheelbase_within_10mm():
    """Section 8.5 AC-1: 2-click 3D wheelbase measurement matches true 990 mm within ±10 mm."""
    cfg = RuntimeConfig(force_simulation=True, sim_static_mode=True)
    sim = SyntheticCyclistGenerator(cfg)
    _rgb, depth_mm, _gt = sim.generate(frame_id=1)

    # Project true rear_axle (-415, 152, 2000) and front_axle (+575, 152, 2000)
    u_rear, v_rear = sim._project(-415.0, 152.0, 2000.0)
    u_front, v_front = sim._project(575.0, 152.0, 2000.0)
    u_bb, v_bb = sim._project(0.0, 220.0, 2000.0)
    u_sad, v_sad = sim._project(-205.0, -425.0, 2000.0)
    u_bar, v_bar = sim._project(485.0, -380.0, 2000.0)

    res = measure_bike_geometry(
        clicks=[
            {"name": "bb", "u": u_bb, "v": v_bb},
            {"name": "saddle", "u": u_sad, "v": v_sad},
            {"name": "handlebar", "u": u_bar, "v": v_bar},
            {"name": "front_axle", "u": u_front, "v": v_front},
            {"name": "rear_axle", "u": u_rear, "v": v_rear},
        ],
        depth_mm=depth_mm,
        intrinsics=cfg.intrinsics,
    )

    assert res["used_2d_fallback"] is False
    assert res["wheelbase_mm"] is not None
    assert abs(res["wheelbase_mm"] - 990.0) <= 10.0
    assert res["saddle_height_mm"] is not None and 665.0 <= res["saddle_height_mm"] <= 690.0
    assert res["stack_mm"] is not None and 590.0 <= res["stack_mm"] <= 610.0
    assert res["reach_mm"] is not None and 475.0 <= res["reach_mm"] <= 495.0


def test_2d_fallback_when_depth_zero():
    """If thin frame tubes return 0 mm depth, 2D fallback uses known_wheelbase_mm / pixel_dist."""
    cfg = RuntimeConfig(force_simulation=True)
    zero_depth = np.zeros((480, 640), dtype=np.uint16)

    res = measure_bike_geometry(
        clicks=[
            {"name": "front_axle", "u": 484.0, "v": 283.0},
            {"name": "rear_axle", "u": 202.0, "v": 283.0},
            {"name": "bb", "u": 320.0, "v": 302.0},
            {"name": "saddle", "u": 259.0, "v": 108.0},
        ],
        depth_mm=zero_depth,
        intrinsics=cfg.intrinsics,
        known_wheelbase_mm=990.0,
    )
    assert res["used_2d_fallback"] is True
    assert abs(res["wheelbase_mm"] - 990.0) <= 2.0
    assert res["saddle_height_mm"] is not None and res["saddle_height_mm"] > 650.0
