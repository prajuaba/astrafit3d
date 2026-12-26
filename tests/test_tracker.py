"""Unit & Acceptance tests for Hybrid Pose + HSV Neon Sticker Marker Tracker (FR-2)."""

from __future__ import annotations

import numpy as np
import pytest

from backend.camera_manager import SyntheticCyclistGenerator
from backend.config import RuntimeConfig
from backend.tracker import HybridTracker, STICKER_JOINTS


@pytest.mark.parametrize("color", ["NEON_GREEN", "NEON_PINK", "NEON_ORANGE"])
def test_sticker_locking_all_hsv_presets(color: str):
    cfg = RuntimeConfig(
        force_simulation=True,
        sim_static_mode=True,
        tracking_mode="HYBRID_STICKER",
        sticker_color=color,
    )
    sim = SyntheticCyclistGenerator(cfg)
    tracker = HybridTracker(cfg)

    rgb, depth_mm, gt = sim.generate(frame_id=1)
    res = tracker.track_frame(rgb, depth_mm, side="right", sim_gt=gt)

    assert res.locked_count == len(STICKER_JOINTS)
    for j in STICKER_JOINTS:
        assert res.lock_status[j] == "LOCKED"


def test_acceptance_hybrid_sticker_rms_jitter_under_4mm():
    """Section 8.5 AC-2: HYBRID_STICKER mode achieves joint centroid jitter <= 4 mm RMS over 100 static frames."""
    cfg = RuntimeConfig(
        force_simulation=True,
        sim_static_mode=True,
        tracking_mode="HYBRID_STICKER",
        sticker_color="NEON_GREEN",
    )
    sim = SyntheticCyclistGenerator(cfg)
    tracker = HybridTracker(cfg)

    positions = {j: [] for j in STICKER_JOINTS}
    for i in range(100):
        rgb, depth_mm, gt = sim.generate(frame_id=i)
        res = tracker.track_frame(rgb, depth_mm, side="right", sim_gt=gt)
        assert res.locked_count == len(STICKER_JOINTS)
        for j in STICKER_JOINTS:
            positions[j].append(res.keypoints_3d[j])

    for j in STICKER_JOINTS:
        arr = np.asarray(positions[j], dtype=np.float64)
        mean_pos = np.mean(arr, axis=0)
        diffs = arr - mean_pos
        rms_mm = float(np.sqrt(np.mean(np.sum(diffs ** 2, axis=1))))
        assert rms_mm <= 4.0, f"Joint {j} RMS jitter {rms_mm:.2f} mm exceeded 4.0 mm limit"


def test_occlusion_interpolation_and_fallback():
    """Verify <=3 frame dropout uses INTERPOLATED, then transitions to FALLBACK on frame 4."""
    cfg = RuntimeConfig(
        force_simulation=True,
        sim_static_mode=True,
        tracking_mode="HYBRID_STICKER",
        sticker_color="NEON_GREEN",
    )
    sim = SyntheticCyclistGenerator(cfg)
    tracker = HybridTracker(cfg)

    rgb, depth_mm, gt = sim.generate(frame_id=1)
    r0 = tracker.track_frame(rgb, depth_mm, side="right", sim_gt=gt)
    assert r0.lock_status["hip"] == "LOCKED"

    # Occlude all stickers by passing blank dark RGB frame
    occluded_rgb = np.full_like(rgb, 25)
    for step in range(1, 4):
        r = tracker.track_frame(occluded_rgb, depth_mm, side="right", sim_gt=gt)
        assert r.lock_status["hip"] == "INTERPOLATED", f"Expected INTERPOLATED at dropout frame {step}"

    r4 = tracker.track_frame(occluded_rgb, depth_mm, side="right", sim_gt=gt)
    assert r4.lock_status["hip"] == "FALLBACK"
