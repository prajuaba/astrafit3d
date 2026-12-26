"""Unit tests for Auto-Optimize Fit Solver, Pain Map, Aero CdA, Fatigue-Drift, Symmetry, and Frame Matcher."""

from __future__ import annotations

from backend.solver import (
    compare_symmetry,
    estimate_aero_cda,
    match_target_frame,
    optimize_fit,
    simulate_fatigue_drift,
)


def test_aero_cda_formula():
    cda_ref, pw_ref = estimate_aero_cda(41.0)
    assert cda_ref == 0.325
    assert pw_ref == 0.0

    # Lower torso -> lower CdA -> positive watts saved
    cda_aero, pw_aero = estimate_aero_cda(31.0)
    assert abs(cda_aero - (0.325 - 10 * 0.0042)) < 1e-4
    assert pw_aero > 20.0

    # Clamping checks
    assert estimate_aero_cda(0.0)[0] == 0.24
    assert estimate_aero_cda(90.0)[0] == 0.42


def test_optimize_with_pain_map_weights():
    base_metrics = {
        "max_knee_ext": 144.0,
        "closed_hip_angle": 52.0,
        "torso_angle": 40.0,
        "shoulder_flexion": 85.0,
        "elbow_flexion": 158.0,
        "kops_mm": 0.0,
        "lateral_knee_wobble_mm": 4.0,
    }
    clean = optimize_fit(base_metrics, pain_points=[], goal="endurance")
    assert clean["delta_saddle_h"] == 0.0
    assert clean["delta_spacers"] == 0.0

    pain_ant_knee = optimize_fit(base_metrics, pain_points=["anterior_knee", "lower_back"], goal="endurance")
    assert pain_ant_knee["delta_saddle_h"] > 0.0
    assert pain_ant_knee["delta_spacers"] > 0.0
    assert pain_ant_knee["delta_stem"] < 0.0

    pain_post_knee = optimize_fit(base_metrics, pain_points=["posterior_knee"], goal="endurance")
    assert pain_post_knee["delta_saddle_h"] < 0.0


def test_fatigue_drift_simulation():
    risky = simulate_fatigue_drift(
        {
            "lateral_knee_wobble_mm": 8.5,
            "torso_angle": 36.0,
            "shoulder_flexion": 90.0,
            "elbow_flexion": 168.0,
            "closed_hip_angle": 43.0,
        },
        flexibility_score=1,
        pain_points=["lower_back", "neck_shoulders"],
    )
    assert risky["risk_level"] == "High"
    assert risky["projected_knee_wobble_mm"] > 10.0


def test_frame_matcher_optimal_and_warnings():
    opt = match_target_frame(eff_stack_mm=615.0, eff_reach_mm=480.0, target_frame="Endurance 54")
    assert opt["status"] == "OPTIMAL"
    assert 0.0 <= opt["spacers_mm"] <= 40.0
    assert 70.0 <= opt["stem_mm"] <= 130.0

    extreme = match_target_frame(eff_stack_mm=680.0, eff_reach_mm=430.0, target_frame="Aero Race 54")
    assert extreme["status"] in ("WARNING", "OUT_OF_RANGE")
    assert len(extreme["warnings"]) >= 1


def test_symmetry_comparison():
    balanced = compare_symmetry(
        {"max_knee_ext": 144.0, "lateral_knee_wobble_mm": 4.0, "closed_hip_angle": 52.0},
        {"max_knee_ext": 145.5, "lateral_knee_wobble_mm": 5.5, "closed_hip_angle": 51.0},
    )
    assert balanced["asymmetric"] is False

    asym = compare_symmetry(
        {"max_knee_ext": 148.0, "lateral_knee_wobble_mm": 3.0, "closed_hip_angle": 52.0},
        {"max_knee_ext": 143.5, "lateral_knee_wobble_mm": 9.5, "closed_hip_angle": 50.0},
    )
    assert asym["asymmetric"] is True
    assert len(asym["flags"]) == 2
