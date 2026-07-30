"""Scale/shift-invariant comparison of two relative-depth (disparity) maps.

Depth Anything predicts only *relative* depth, so before comparing a
"degraded" prediction against the clean pseudo-ground-truth we fit a per-image
affine transform (scale a, shift b) in the disparity domain by least squares
(the standard MiDaS protocol).

Metrics reported (all scale/shift invariant):
  - delta1   : fraction of pixels with max(z/z*, z*/z) < 1.25  (higher = better)
  - absrel   : mean |z - z*| / z*   in the depth domain        (lower  = better)
  - rmse_n   : RMSE of aligned disparity, normalised by the target's std
               (lower = better; numerically stable, used for temporal flicker)

Depth is obtained as 1/disparity with the disparity floored at 1% of the
target's max, i.e. depth is capped at 100x the nearest depth. Without this cap
the 1/disp inversion explodes for far pixels (disp -> 0) and AbsRel diverges.
"""
from __future__ import annotations
import numpy as np


def align_affine(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Least-squares fit  a*pred + b ~= target  (disparity domain)."""
    p = pred.reshape(-1).astype(np.float64)
    t = target.reshape(-1).astype(np.float64)
    A = np.stack([p, np.ones_like(p)], axis=1)
    sol, *_ = np.linalg.lstsq(A, t, rcond=None)
    a, b = sol
    return (a * pred + b).astype(np.float32)


def compare(pred_disp: np.ndarray, target_disp: np.ndarray) -> dict:
    aligned = align_affine(pred_disp, target_disp)

    # --- stable depth-domain metrics (floored disparity) ---
    both_min = min(float(aligned.min()), float(target_disp.min()))
    shift = 0.0 if both_min > 1e-3 else (-both_min + 1e-3)
    tp = target_disp + shift
    ap = aligned + shift
    floor = 0.01 * float(tp.max())            # cap depth at 100x nearest
    tp = np.clip(tp, floor, None)
    ap = np.clip(ap, floor, None)
    z_gt = 1.0 / tp
    z_pr = 1.0 / ap
    absrel = float(np.mean(np.abs(z_pr - z_gt) / z_gt))
    ratio = np.maximum(z_pr / z_gt, z_gt / z_pr)
    delta1 = float(np.mean(ratio < 1.25))

    # --- stable normalised-disparity RMSE ---
    std = float(target_disp.std()) + 1e-6
    rmse_n = float(np.sqrt(np.mean((aligned - target_disp) ** 2)) / std)

    return {"absrel": absrel, "delta1": delta1, "rmse_n": rmse_n}
