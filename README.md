# Bailamos K-Street Dance 3D Motion Pack — SMPL-X + 30-Finger WiLoR 3D MANO Sample & Loaders

[![Live 360° 3D Viewer](https://img.shields.io/badge/Live_360%C2%B0_Viewer-Inspect_in_Browser-22c55e?style=for-the-badge)](https://bailamos-motion-sales.tiktok-translator-website.workers.dev/en)
[![Vol. 1 Solo Pack](https://img.shields.io/badge/Vol.1_Solo_Pack-9_Clips_%2479+-0ea5e9?style=for-the-badge)](https://kangaroo425.gumroad.com/l/bailamos-kstreet-vol1)
[![Vol. 2 Multi-Dancer](https://img.shields.io/badge/Vol.2_Multi--Dancer-10_Clips_%24119+-f59e0b?style=for-the-badge)](https://kangaroo425.gumroad.com/l/bailamos-kstreet-vol2)
[![Vol. 3 Underground Battle](https://img.shields.io/badge/Vol.3_Underground_Battle-10_Clips_%24149+-ec4899?style=for-the-badge)](https://kangaroo425.gumroad.com/l/bailamos-kstreet-vol3)

**100% rights-cleared, audio-stripped 3D human & dexterous-hand motion data** performed by Korean professional street dancers (Locking, Popping, Hip-Hop, Freestyle, Duets & Crew Battles) — built for **Physical AI / Humanoid Whole-Body Control, Dexterous Hand R&D, VFX, Game Dev (Unreal/Unity/Blender), and Virtual Idols**.

![Bailamos Locking Point v6 — NLF 5x-TTA + CVPR 2025 WiLoR 3D MANO](assets/poster-fullbody-locking.jpg)

> **Above:** Clip `01_fullbody_locking_cloth` (v6) — RGB Input + 2D Lock | **SMPL-X 10,475-vert mesh + CVPR 2025 WiLoR 3D MANO 3x-TTA** (individual Locking Point index extension + curled fist across 30 finger joints / 90-DOF) | **55-Joint Humanoid Retarget Rig**.

---

## Why Street Dance for Physical AI & 3D Animation?

Standard walking and pick-and-place mocap datasets rarely stress-test dynamic agility or dexterous hands. Our Seoul pro dancer captures deliver:

- **Sharp Acceleration & Instant Locking Stops**: High-torque pops, drops, spins, and crisp 0.1s holds for humanoid balance & retargeting benchmarks.
- **Articulated 30-Finger Hand Motion (90-DOF)**: CVPR 2025 **WiLoR 3D MANO** + multi-scale hand-crop locking captures distinct **Locking Points** (extended index finger vs. curled fist), spreads, and locks.
- **Loose Streetwear & Multi-Dancer Occlusion**: Hoodies, baggy pants, overlapping 2–3 dancer interactions in a shared metric world coordinate frame.
- **100% Rights-Cleared & Audio-Stripped**: Direct performer release signed; every video track has zero audio (`-an`), eliminating music copyright risk for commercial & AI training workflows.

![Multi-Dancer 2P Checkerboard Street Duet — Shared World SMPL-X](assets/poster-ig-checker.jpg)

---

## Commercial Motion Packs (29 Clips · 44 Dancer Tracks · 21,477 Frames)

| Pack | Scope | Highlights | Formats Included | License & Direct Download |
| :--- | :--- | :--- | :--- | :--- |
| **Vol. 1 — Solo Pack** | 9 Solo Clips · 5,681 frames | Includes **v6 WiLoR 3D MANO Locking Point**, Popping, Freestyle, Power Drops | `SMPL-X .npz` (165-DOF), `55J .bvh` (30 fingers), solid `.obj`, `3D .json`, muted `.mp4` | **[Gumroad Vol. 1 ($79 Indie / $299 Commercial)](https://kangaroo425.gumroad.com/l/bailamos-kstreet-vol1)** |
| **Vol. 2 — Multi-Dancer** | 10 Clips · 19 Tracks · 6,627 frames | 2P & 3P synchronized street duets & studio trios in shared world coordinates | `Multi-SMPL-X .npz`, per-dancer `55J .bvh`, combined `.obj`, `3D .json`, muted `.mp4` | **[Gumroad Vol. 2 ($119 Indie / $399 Commercial)](https://kangaroo425.gumroad.com/l/bailamos-kstreet-vol2)** |
| **Vol. 3 — Underground Battle & Crew** | 10 Clips · 16 Tracks · 9,169 frames | Live Korean underground battle cyphers, 2P/3P crew showcases, up to **96.6% conf** | `Multi-SMPL-X .npz`, per-dancer `55J .bvh`, combined `.obj`, `3D .json`, muted `.mp4` | **[Gumroad Vol. 3 ($149 Indie / $449 Commercial)](https://kangaroo425.gumroad.com/l/bailamos-kstreet-vol3)** |
| **Custom 120Hz Capture (B2B)** | Bespoke Seoul Studio Shoot | Optical / IMU + Hand-Glove + multi-view RGB tailored to your robot or pipeline | Custom FBX / BVH / SMPL-X / USD / C3D | **[Request Custom Pilot / Free Eval ZIP](https://bailamos-motion-sales.tiktok-translator-website.workers.dev/en)** |

- **Inspect live in browser (no login required):** [360° Interactive Multi-Humanoid & 30-Finger Web Viewer](https://bailamos-motion-sales.tiktok-translator-website.workers.dev/en)

---

## Quick Start — Inspect Included v6 WiLoR 3D Sample

This repository bundles the real 15fps 55-joint preview trajectory of Clip `01_fullbody_locking_cloth` (`sample_data/locking_wilor_v6_preview.json`) plus clean NumPy loaders for full commercial `.npz` archives (single & multi-dancer).

```bash
git clone https://github.com/kang186541-lab/bailamos-kstreet-smplx-sample.git
cd bailamos-kstreet-smplx-sample
python scripts/inspect_locking_point.py
```

### Loading Full Commercial `.npz` Packs (Isaac Gym / MuJoCo / PyTorch / Blender)

```python
from scripts.load_smplx_npz import load_bailamos_npz

clip = load_bailamos_npz("01_fullbody_locking_cloth/smplx_motion_world.npz")
print(clip["fps"])                 # 30.0
print(clip["pose_rotvecs"].shape)  # (900, 55, 3) -> 165-DOF SMPL-X axis-angle
print(clip["joints3d_world_m"].shape)  # (900, 55, 3) -> Y-up world meters, grounded at y=0
print(clip["betas"].shape)         # (10,) -> temporally locked body shape
```

### Coordinate & Joint Convention
- **Coordinate System**: Right-handed **Y-up world meters**, pelvis centered at `(x, z) ≈ (0, 0)`, stance feet grounded at `y = 0`.
- **55 SMPL-X Joints**:
  - `0..21`: Core body + head + wrists (`pelvis`, `left/right_hip`, `spine1..3`, `knee`, `ankle`, `foot`, `neck`, `collar`, `head`, `shoulder`, `elbow`, `wrist`)
  - `22..24`: `jaw`, `left_eye_smplhf`, `right_eye_smplhf`
  - `25..39`: **Left hand 15 finger joints** (`index1..3`, `middle1..3`, `pinky1..3`, `ring1..3`, `thumb1..3`)
  - `40..54`: **Right hand 15 finger joints** (`index1..3`, `middle1..3`, `pinky1..3`, `ring1..3`, `thumb1..3`)

---

## Request Free Full-Clip Evaluation ZIP or Custom Capture
- **Web Portal & 360° Viewer**: https://bailamos-motion-sales.tiktok-translator-website.workers.dev/en
- **B2B / Research Inquiries**: `kang186541@gmail.com`

## License
- Python loader scripts in `scripts/` are released under the **MIT License**.
- Sample motion trajectory (`sample_data/locking_wilor_v6_preview.json`) and preview renders (`assets/*.jpg`) are provided for **non-commercial evaluation & inspection only**. For indie, commercial studio, game, VFX, or AI training rights, license Vol. 1 / Vol. 2 / Vol. 3 on Gumroad or contact Bailamos Seoul.
