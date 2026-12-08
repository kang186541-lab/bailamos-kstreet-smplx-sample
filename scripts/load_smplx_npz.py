#!/usr/bin/env python3
"""Reference loader for Bailamos commercial Vol. 1 / Vol. 2 / Vol. 3 SMPL-X .npz archives."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np


def load_bailamos_npz(npz_path: str | Path) -> dict[str, Any]:
    """Load either a single-dancer (Vol. 1) or multi-dancer (Vol. 2 / Vol. 3) SMPL-X .npz archive.

    Returns a dictionary containing:
      - fps: float
      - is_multi_person: bool
      - pose_rotvecs: (T, 55, 3) or (P, T, 55, 3) float32 SMPL-X axis-angle rotations (165-DOF/dancer)
      - betas: (10,) or (P, 10) float32 locked body shape parameters
      - trans_world_m: (T, 3) or (P, T, 3) float32 root pelvis positions in Y-up meters
      - joints3d_world_m: (T, 55, 3) or (P, T, 55, 3) float32 world 3D joints in Y-up meters
      - kintree_parents: (55,) int32 parent indices (-1 for pelvis root)
      - joint_names: list[str] of 55 SMPL-X joint names
      - visibility_mask: (P, T) bool (present on multi-dancer packs)
    """
    data = np.load(str(npz_path), allow_pickle=False)
    pose = data["pose_rotvecs"].astype(np.float32)
    is_multi = pose.ndim == 4
    out: dict[str, Any] = {
        "fps": float(np.asarray(data["fps"]).reshape(-1)[0]),
        "is_multi_person": is_multi,
        "pose_rotvecs": pose,
        "betas": data["betas"].astype(np.float32),
        "trans_world_m": data["trans_world_m"].astype(np.float32),
        "joints3d_world_m": data["joints3d_world_m"].astype(np.float32),
        "kintree_parents": data["kintree_parents"].astype(np.int32),
        "joint_names": [str(x) for x in data["joint_names"].tolist()],
    }
    if "visibility_mask" in data:
        out["visibility_mask"] = data["visibility_mask"].astype(bool)
    return out


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python scripts/load_smplx_npz.py <path/to/smplx_motion_world.npz>")
        sys.exit(0)
    clip = load_bailamos_npz(sys.argv[1])
    print("Loaded Bailamos SMPL-X archive:")
    print(f"  multi_person     : {clip['is_multi_person']}")
    print(f"  fps              : {clip['fps']:.2f}")
    print(f"  pose_rotvecs     : {clip['pose_rotvecs'].shape}")
    print(f"  joints3d_world_m : {clip['joints3d_world_m'].shape}")
    print(f"  betas            : {clip['betas'].shape}")
