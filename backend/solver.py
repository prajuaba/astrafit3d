"""Rule-based Auto-Optimize Fit Solver, Pain Map weighting, Aero CdA, Fatigue-Drift, Symmetry & Frame Matcher."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from backend.config import OPTIMAL_ZONES, TARGET_FRAMES


def estimate_aero_cda(torso_angle_deg: float) -> Tuple[float, float]:
    """FR-4.5 Dynamic Aero / CdA Drag Estimator.

    CdA = clamp(0.325 + (torso_angle - 41) * 0.0042, 0.24, 0.42) m^2
    delta_P_aero@35km/h = (0.325 - CdA) * 620 W
    """
    cda = max(0.24, min(0.42, 0.325 + (torso_angle_deg - 41.0) * 0.0042))
    delta_p_w = (0.325 - cda) * 620.0
    return round(cda, 4), round(delta_p_w, 1)


def simulate_fatigue_drift(
    metrics: Dict[str, float],
    flexibility_score: int = 3,
    pain_points: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """FR-4.6 +60m Fatigue-Drift Simulation predicting late-ride posture breakdown."""
    pains = set(pain_points or [])
    base_wobble = float(metrics.get("lateral_knee_wobble_mm", 4.0))
    base_torso = float(metrics.get("torso_angle", 40.0))
    base_shoulder = float(metrics.get("shoulder_flexion", 85.0))
    base_elbow = float(metrics.get("elbow_flexion", 158.0))
    base_hip = float(metrics.get("closed_hip_angle", 52.0))

    stiffness_factor = max(0.7, 1.3 - 0.15 * flexibility_score)
    pred_wobble = round(base_wobble + 4.0 * stiffness_factor, 1)
    # Torso rounding & shoulder creep under fatigue
    torso_rounding_deg = round(3.5 * stiffness_factor + (1.5 if "lower_back" in pains else 0.0), 1)
    pred_torso = round(max(22.0, base_torso - torso_rounding_deg), 1)
    pred_shoulder = round(base_shoulder + 4.5 * stiffness_factor + (2.0 if "neck_shoulders" in pains else 0.0), 1)
    pred_elbow = round(min(179.0, base_elbow + 6.0 * stiffness_factor), 1)

    risk_score = 0
    reasons: List[str] = []
    if pred_wobble > 10.0:
        risk_score += 2
        reasons.append(f"Late-ride knee wobble projected at {pred_wobble} mm (>10 mm).")
    elif pred_wobble > 7.5:
        risk_score += 1

    if pred_shoulder > 92.0:
        risk_score += 2
        reasons.append(f"Shoulder creep projected at {pred_shoulder}° (>92° over-reach).")
    if pred_elbow > 170.0:
        risk_score += 1
        reasons.append(f"Elbow lock risk at {pred_elbow}° (>170°).")
    if base_hip < 46.0:
        risk_score += 2
        reasons.append(f"Tight hip closure ({base_hip}°) will accelerate lumbar fatigue.")
    if len(pains) >= 2:
        risk_score += 1

    if risk_score >= 4:
        risk = "High"
    elif risk_score >= 2:
        risk = "Moderate"
    else:
        risk = "Low"

    return {
        "horizon_min": 60,
        "risk_level": risk,
        "projected_knee_wobble_mm": pred_wobble,
        "projected_torso_angle": pred_torso,
        "torso_rounding_deg": torso_rounding_deg,
        "projected_shoulder_flexion": pred_shoulder,
        "projected_elbow_flexion": pred_elbow,
        "notes": reasons or ["Posture stability holds within safe margins over +60 min."],
    }


def evaluate_metric_alerts(
    metrics: Dict[str, float],
    goal: str = "endurance",
) -> List[Dict[str, Any]]:
    """Compare biomechanical metrics against optimal zones and FR-3 alert thresholds."""
    zones = OPTIMAL_ZONES.get(goal, OPTIMAL_ZONES["endurance"])
    alerts: List[Dict[str, Any]] = []

    hard_limits = {
        "max_knee_ext": (135.0, 152.0),
        "closed_hip_angle": (44.0, 90.0),
        "torso_angle": (30.0, 52.0),
        "shoulder_flexion": (75.0, 92.0),
        "elbow_flexion": (140.0, 170.0),
        "kops_mm": (-20.0, 20.0),
        "lateral_knee_wobble_mm": (0.0, 10.0),
    }

    for key, (opt_lo, opt_hi) in zones.items():
        if key not in metrics:
            continue
        val = float(metrics[key])
        h_lo, h_hi = hard_limits.get(key, (opt_lo, opt_hi))
        if opt_lo <= val <= opt_hi:
            status = "OK"
        elif val < h_lo or val > h_hi:
            status = "ALERT"
        else:
            status = "WARN"
        alerts.append(
            {
                "metric": key,
                "value": round(val, 1),
                "optimal_min": opt_lo,
                "optimal_max": opt_hi,
                "status": status,
            }
        )
    return alerts


def optimize_fit(
    metrics: Dict[str, float],
    pain_points: Optional[List[str]] = None,
    goal: str = "endurance",
    flexibility_score: int = 3,
) -> Dict[str, Any]:
    """FR-4.4 Instant Auto-Optimize Fit Solver with Pain Map weighting."""
    pains = set(pain_points or [])
    zones = OPTIMAL_ZONES.get(goal, OPTIMAL_ZONES["endurance"])

    knee = float(metrics.get("max_knee_ext", 145.0))
    hip = float(metrics.get("closed_hip_angle", 52.0))
    torso = float(metrics.get("torso_angle", 40.0))
    shoulder = float(metrics.get("shoulder_flexion", 85.0))
    elbow = float(metrics.get("elbow_flexion", 158.0))
    kops = float(metrics.get("kops_mm", 0.0))
    wobble = float(metrics.get("lateral_knee_wobble_mm", 4.0))

    delta_saddle_h = 0.0
    delta_setback = 0.0
    delta_stem = 0.0
    delta_spacers = 0.0
    recs: List[str] = []

    # 1. Saddle height from Max Knee Extension (~3 mm per 1 deg knee angle)
    knee_target = 0.5 * (zones["max_knee_ext"][0] + zones["max_knee_ext"][1])
    if knee < zones["max_knee_ext"][0]:
        delta_saddle_h += (knee_target - knee) * 2.5
        recs.append(f"Raise saddle: knee extension ({knee:.1f}°) is below optimal {zones['max_knee_ext'][0]:.0f}–{zones['max_knee_ext'][1]:.0f}°.")
    elif knee > zones["max_knee_ext"][1]:
        delta_saddle_h -= (knee - knee_target) * 2.5
        recs.append(f"Lower saddle: knee extension ({knee:.1f}°) exceeds optimal {zones['max_knee_ext'][1]:.0f}°.")

    # 2. Saddle fore-aft setback from KOPS (+setback = move saddle backward)
    kops_lo, kops_hi = zones["kops_mm"]
    if kops > kops_hi:
        # Knee too far forward of pedal -> move saddle back (+setback)
        delta_setback += (kops - 0.5 * (kops_lo + kops_hi)) * 0.75
        recs.append(f"Shift saddle rearward: KOPS ({kops:+.1f} mm) is forward of pedal spindle.")
    elif kops < kops_lo:
        delta_setback -= (0.5 * (kops_lo + kops_hi) - kops) * 0.75
        recs.append(f"Shift saddle forward: KOPS ({kops:+.1f} mm) is behind pedal spindle.")

    # 3. Cockpit stack from Torso Angle & Closed Hip Angle
    torso_lo, torso_hi = zones["torso_angle"]
    torso_target = 0.5 * (torso_lo + torso_hi)
    if torso < torso_lo:
        delta_spacers += (torso_target - torso) * 2.2
        recs.append(f"Add headset spacers: torso ({torso:.1f}°) is too low for '{goal}' target ({torso_lo:.0f}–{torso_hi:.0f}°).")
    elif torso > torso_hi:
        delta_spacers -= (torso - torso_target) * 2.0
        recs.append(f"Reduce spacers for better aero efficiency: torso ({torso:.1f}°) is upright for '{goal}'.")

    if hip < zones["closed_hip_angle"][0]:
        delta_spacers += 8.0
        recs.append(f"Open hip angle ({hip:.1f}° < {zones['closed_hip_angle'][0]:.0f}°): raise cockpit or consider shorter cranks.")

    # 4. Stem reach from Shoulder Flexion & Elbow Lock
    sh_lo, sh_hi = zones["shoulder_flexion"]
    if shoulder > sh_hi:
        delta_stem -= (shoulder - 0.5 * (sh_lo + sh_hi)) * 2.2
        recs.append(f"Shorten stem reach: shoulder flexion ({shoulder:.1f}°) indicates over-reach (> {sh_hi:.0f}°).")
    elif shoulder < sh_lo:
        delta_stem += (0.5 * (sh_lo + sh_hi) - shoulder) * 2.0
        recs.append(f"Lengthen stem reach: shoulder flexion ({shoulder:.1f}°) is cramped (< {sh_lo:.0f}°).")

    if elbow > 170.0:
        delta_stem -= 10.0
        recs.append(f"Locked elbows ({elbow:.1f}° > 170°): shorten stem by ~10 mm to restore relaxed bend.")

    if wobble > 10.0:
        recs.append(f"High lateral knee wobble ({wobble:.1f} mm > 10 mm): inspect cleat alignment, stance width, or varus wedges.")

    # 5. Pain Map Weighting (FR-4.3)
    if "anterior_knee" in pains:
        delta_saddle_h += 4.0
        delta_setback += 4.0
        recs.append("Pain Map [Anterior Knee]: bias saddle +4 mm higher and +4 mm back to reduce patellofemoral load.")
    if "posterior_knee" in pains:
        delta_saddle_h -= 6.0
        recs.append("Pain Map [Posterior Knee]: lower saddle -6 mm to relieve hamstring/popliteal tension.")
    if "lower_back" in pains:
        delta_spacers += 8.0
        delta_stem -= 8.0
        recs.append("Pain Map [Lower Back]: raise stack (+8 mm) and shorten reach (-8 mm) to reduce lumbar flexion.")
    if "neck_shoulders" in pains:
        delta_spacers += 6.0
        delta_stem -= 8.0
        recs.append("Pain Map [Neck/Shoulders]: shorten stem and elevate cockpit to unload cervical extensors.")
    if "hands_numbness" in pains:
        delta_spacers += 6.0
        delta_setback += 4.0
        recs.append("Pain Map [Hands Numbness]: raise bars and shift center of mass slightly rearward off palms.")
    if "saddle_pressure" in pains:
        delta_saddle_h -= 3.0
        recs.append("Pain Map [Saddle Pressure]: slight saddle drop (-3 mm) and verify neutral 0° to -1° nose tilt.")

    # Flexibility adjustment (stiff riders benefit from slightly more stack / less reach)
    if flexibility_score <= 2:
        delta_spacers += 5.0
        delta_stem -= 5.0
        recs.append("Low flexibility (score <= 2): applied +5 mm stack / -5 mm reach comfort bias.")

    # Clamp to safe single-step fit adjustments
    delta_saddle_h = round(max(-30.0, min(30.0, delta_saddle_h)), 1)
    delta_setback = round(max(-25.0, min(25.0, delta_setback)), 1)
    delta_stem = round(max(-30.0, min(30.0, delta_stem)), 1)
    delta_spacers = round(max(-25.0, min(35.0, delta_spacers)), 1)

    if not recs:
        recs.append("All tracked biomechanical angles are within optimal target zones. No mechanical changes needed.")

    cda, power_delta = estimate_aero_cda(torso)
    fatigue = simulate_fatigue_drift(metrics, flexibility_score=flexibility_score, pain_points=list(pains))
    alerts = evaluate_metric_alerts(metrics, goal=goal)

    return {
        "delta_saddle_h": delta_saddle_h,
        "delta_setback": delta_setback,
        "delta_stem": delta_stem,
        "delta_spacers": delta_spacers,
        "recommendations": recs,
        "alerts": alerts,
        "aero_cda": cda,
        "aero_power_delta_w": power_delta,
        "fatigue_simulation": fatigue,
    }


def match_target_frame(
    eff_stack_mm: float,
    eff_reach_mm: float,
    target_frame: str,
) -> Dict[str, Any]:
    """FR-4.7 New-Bike Frame Matcher.

    Computes required spacers (0-40 mm optimal) and stem length (70-130 mm optimal)
    to reproduce a rider's fitted effective cockpit Stack & Reach on a target frame.
    """
    frame = TARGET_FRAMES.get(target_frame)
    if frame is None:
        # Case-insensitive fallback lookup
        for k, v in TARGET_FRAMES.items():
            if k.lower() == target_frame.lower():
                frame = v
                break
    if frame is None:
        raise KeyError(f"Unknown target frame '{target_frame}'. Available: {list(TARGET_FRAMES.keys())}")

    f_stack = float(frame["stack_mm"])
    f_reach = float(frame["reach_mm"])
    hta_rad = math.radians(float(frame["head_tube_angle_deg"]))

    # Standard headset top cap ~15 mm; stem clamp vertical contribution ~10 mm
    headset_cap_mm = 15.0
    stem_vertical_mm = 10.0

    # Vertical delta covered by spacers along steerer tube (sin(HTA))
    needed_vertical = eff_stack_mm - f_stack - headset_cap_mm - stem_vertical_mm
    spacers_mm = round(needed_vertical / max(math.sin(hta_rad), 0.5), 1)

    # Spacers move stem clamp rearward by spacers_mm * cos(HTA)
    spacer_reach_shift = max(0.0, spacers_mm) * math.cos(hta_rad)
    # Effective reach = frame_reach - spacer_reach_shift + stem_length * cos(stem_angle) + bar_reach_drop(~0 if measured to tops/clamp)
    stem_mm = round(eff_reach_mm - f_reach + spacer_reach_shift, 1)

    warnings: List[str] = []
    if spacers_mm < 0.0:
        warnings.append(f"Frame stack is too tall (requires {spacers_mm:.0f} mm spacers; below 0 mm).")
    elif spacers_mm > 40.0:
        warnings.append(f"Excessive spacer stack required ({spacers_mm:.0f} mm > 40 mm safe steerer limit).")

    if stem_mm < 70.0:
        warnings.append(f"Stem too short ({stem_mm:.0f} mm < 70 mm); frame reach is too long.")
    elif stem_mm > 130.0:
        warnings.append(f"Stem too long ({stem_mm:.0f} mm > 130 mm); frame reach is too short.")

    if not warnings:
        status = "OPTIMAL"
    elif (
        spacers_mm < -10.0
        or spacers_mm > 55.0
        or stem_mm < 55.0
        or stem_mm > 145.0
    ):
        status = "OUT_OF_RANGE"
    else:
        status = "WARNING"

    return {
        "target_frame": str(frame["name"]),
        "frame_stack_mm": f_stack,
        "frame_reach_mm": f_reach,
        "eff_stack_mm": round(eff_stack_mm, 1),
        "eff_reach_mm": round(eff_reach_mm, 1),
        "spacers_mm": spacers_mm,
        "stem_mm": stem_mm,
        "status": status,
        "warnings": warnings,
    }


def compare_symmetry(
    right_metrics: Dict[str, float],
    left_metrics: Dict[str, float],
) -> Dict[str, Any]:
    """FR-4.2 Left vs. Right Symmetry Pass.

    Flags asymmetry if |Right_Knee_BDC - Left_Knee_BDC| > 3 deg or |Right_Wobble - Left_Wobble| > 5 mm.
    """
    r_knee = float(right_metrics.get("max_knee_ext", 0.0))
    l_knee = float(left_metrics.get("max_knee_ext", 0.0))
    r_wob = float(right_metrics.get("lateral_knee_wobble_mm", 0.0))
    l_wob = float(left_metrics.get("lateral_knee_wobble_mm", 0.0))
    r_hip = float(right_metrics.get("closed_hip_angle", 0.0))
    l_hip = float(left_metrics.get("closed_hip_angle", 0.0))

    knee_diff = round(abs(r_knee - l_knee), 1)
    wob_diff = round(abs(r_wob - l_wob), 1)
    hip_diff = round(abs(r_hip - l_hip), 1)

    flags: List[str] = []
    if knee_diff > 3.0:
        flags.append(
            f"Knee extension asymmetry: {knee_diff:.1f}° (> 3.0° threshold; R={r_knee:.1f}°, L={l_knee:.1f}°)."
        )
    if wob_diff > 5.0:
        flags.append(
            f"Lateral knee wobble asymmetry: {wob_diff:.1f} mm (> 5.0 mm threshold; R={r_wob:.1f} mm, L={l_wob:.1f} mm)."
        )

    return {
        "knee_bdc_diff_deg": knee_diff,
        "wobble_diff_mm": wob_diff,
        "hip_diff_deg": hip_diff,
        "asymmetric": len(flags) > 0,
        "flags": flags,
    }
