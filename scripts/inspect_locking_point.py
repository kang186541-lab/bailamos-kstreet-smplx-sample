#!/usr/bin/env python3
"""Inspect the bundled Bailamos v6 WiLoR 3D MANO Locking Point preview sample."""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np


def angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    u = a - b
    v = c - b
    denom = float(np.linalg.norm(u) * np.linalg.norm(v)) + 1e-8
    return float(math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(u, v)) / denom)))))


def finger_extension_ratio(jj: np.ndarray, wrist_i: int, tip_i: int, prev_i: int) -> float:
    tip = jj[tip_i] + 0.72 * (jj[tip_i] - jj[prev_i])
    return float(np.linalg.norm(tip - jj[wrist_i]))


def main() -> None:
    sample_path = Path(__file__).resolve().parent.parent / "sample_data" / "locking_wilor_v6_preview.json"
    data = json.loads(sample_path.read_text(encoding="utf-8"))
    frames = np.asarray(data["frames"], dtype=np.float64)  # (T, 55, 3)

    print(f"Clip Title   : {data['title']}")
    print(f"Frames / FPS : {frames.shape[0]} frames @ {data['fps']} fps")
    print(f"SMPL-X Shape : {frames.shape} (55 joints incl. 30 articulated WiLoR MANO finger joints)")
    stance_y = np.minimum(frames[:, 10, 1], frames[:, 11, 1])
    print(f"Ground Check : median stance foot y = {float(np.median(stance_y)):.4f} m")

    # Find peak Right-Hand Locking Point frame (index extended vs middle/ring/pinky curled!)
    best_score = -1.0
    best_fi = 0
    best_ratios: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    for fi in range(frames.shape[0]):
        jj = frames[fi]
        d_idx = finger_extension_ratio(jj, 21, 42, 41)
        d_mid = finger_extension_ratio(jj, 21, 45, 44)
        d_pnk = finger_extension_ratio(jj, 21, 48, 47)
        d_rng = finger_extension_ratio(jj, 21, 51, 50)
        contrast = d_idx - float(np.mean([d_mid, d_pnk, d_rng]))
        if contrast > best_score:
            best_score = contrast
            best_fi = fi
            best_ratios = (d_idx, d_mid, d_rng, d_pnk)

    jj_peak = frames[best_fi]
    r_elb = angle_deg(jj_peak[17], jj_peak[19], jj_peak[21])
    print(f"\nPeak Right-Hand Locking Point @ preview frame {best_fi} (t={best_fi / data['fps']:.2f}s):")
    print(f"  Right elbow extension : {r_elb:.1f} deg")
    print(
        f"  Wrist-to-tip distances: Index={best_ratios[0]*100:.1f} cm  "
        f"Middle={best_ratios[1]*100:.1f} cm  Ring={best_ratios[2]*100:.1f} cm  Pinky={best_ratios[3]*100:.1f} cm"
    )
    print(f"  Index-vs-fist spread  : +{best_score*100:.1f} cm (crisp index point!)")


if __name__ == "__main__":
    main()
