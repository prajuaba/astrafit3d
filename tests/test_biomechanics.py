"""Unit tests for 3D biomechanical angle engine, circle-fit crank phase, and multi-rev averaging."""

from __future__ import annotations

import math

import numpy as np

from backend.biomechanics import (
    MultiRevSample,
    analyze_multi_revolution,
    angle_3d,
    compute_crank_angles_deg,
    fit_circle_2d,
)
from backend.camera_manager import SyntheticCyclistGenerator
from backend.config import RuntimeConfig


def test_angle_3d_exact():
    assert abs(angle_3d((1, 0, 0), (0, 0, 0), (0, 1, 0)) - 90.0) < 1e-6
    assert abs(angle_3d((-1, 0, 0), (0, 0, 0), (1, 0, 0)) - 180.0) < 1e-6
    assert abs(angle_3d((0, 0, 1), (0, 0, 0), (0, 1, 1)) - 45.0) < 1e-6


def test_circle_fit_and_crank_angle_convention():
    # 170 mm crank centered at (10, 220), right side facing +X
    thetas_true = np.linspace(0.0, 2.0 * math.pi, 60, endpoint=False)
    xs = 10.0 + 170.0 * np.sin(thetas_true)
    ys = 220.0 - 170.0 * np.cos(thetas_true)

    cx, cy, r = fit_circle_2d(xs, ys)
    assert abs(cx - 10.0) < 1e-3
    assert abs(cy - 220.0) < 1e-3
    assert abs(r - 170.0) < 1e-3

    deg, _ = compute_crank_angles_deg(xs, ys, side="right")
    # 0 deg at TDC (index 0), 90 deg at 3 o'clock (index 15), 180 deg at BDC (index 30)
    assert min(deg[0], 360.0 - deg[0]) < 1.0
    assert abs(deg[15] - 90.0) < 1.0
    assert abs(deg[30] - 180.0) < 1.0


def test_multi_revolution_analysis_synthetic_cadence():
    cfg = RuntimeConfig(force_simulation=True, sim_cadence_rpm=85.0)
    sim = SyntheticCyclistGenerator(cfg)

    samples = []
    # Simulate 4 seconds at 30 fps (~5.6 revolutions)
    dt = 1.0 / 30.0
    t = 0.0
    for i in range(120):
        # Advance generator clock deterministically via monkeypatched start time
        sim._start_time = 0.0
        # Compute directly at synthetic timestamp by setting _static_theta
        cfg.sim_static_mode = True
        sim._static_theta = (t * (85.0 / 60.0) * 2.0 * math.pi) % (2.0 * math.pi)
        _rgb, _depth, gt = sim.generate(frame_id=i)
        samples.append(MultiRevSample(timestamp=t, keypoints_3d=gt))
        t += dt

    res = analyze_multi_revolution(samples, side="right")
    assert res["revolutions_detected"] >= 4
    assert 75.0 <= res["avg_cadence_rpm"] <= 95.0
    m = res["metrics"]
    assert 130.0 <= m["max_knee_ext"] <= 160.0
    assert 35.0 <= m["closed_hip_angle"] <= 70.0
    assert 35.0 <= m["torso_angle"] <= 46.0
    assert len(res["crank_angles_deg"]) == 72
    assert len(res["curves"]["knee_angle"]) == 72
