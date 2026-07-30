"""Controllable image degradations for the failure-case study.

Two degradation families, each parameterized by a single strength s in [0, 1]:

  underwater(s) : physically-motivated attenuation + backscatter
                  (Jaffe-McGlamery / revised underwater image formation model).
                  I_c = J_c * t_c + B_c * (1 - t_c),  t_c = exp(-beta_c * D)
                  Red attenuates fastest, blue least -> the familiar blue-green
                  cast; backscatter adds a veiling haze that grows with distance.

  lowlight(s)   : multiplicative gain < 1 + gamma darkening + reduced contrast
                  + sensor (Gaussian) noise -> the low-light / low-contrast case.

`underwater` can be modulated by a per-pixel distance map (from the clean
disparity) so that far regions fade more, matching real subsea imagery.
"""
from __future__ import annotations
import numpy as np


def _distance_from_disp(disp: np.ndarray | None, shape) -> np.ndarray:
    """Normalized [0,1] pseudo-distance; 0=near, 1=far. Uniform if disp is None."""
    if disp is None:
        return np.full(shape, 0.5, np.float32)
    d = disp.astype(np.float32)
    d = (d - d.min()) / max(d.max() - d.min(), 1e-6)   # 0..1, near=1 (disp high)
    dist = 1.0 - d                                       # far = 1
    return dist


def underwater(img: np.ndarray, s: float, disp: np.ndarray | None = None) -> np.ndarray:
    """Revised underwater image formation. s in [0,1]; s=0 is the identity.

    I_c = J_c * exp(-beta_c * D) + B_c * (1 - exp(-beta_c * D))
    Red attenuates fastest (blue-green cast); the backscatter term B*(1-t) is
    distance-modulated, so far regions get a bright veil -- exactly the cue the
    depth network misreads as "far". Strengths are scaled so that s~0.9 matches
    the heavy turbidity of the real on-board footage.
    """
    J = img.astype(np.float32) / 255.0
    H, W = J.shape[:2]
    dist = _distance_from_disp(disp, (H, W))
    # s=0 -> beta=0, B=0 -> transmission 1 -> output == input (identity).
    beta = np.array([1.10, 0.55, 0.30], np.float32) * (5.0 * s)
    B = np.array([0.12, 0.34, 0.42], np.float32) * (1.05 * s)
    out = np.empty_like(J)
    for c in range(3):
        t = np.exp(-beta[c] * dist)               # transmission, HxW
        out[..., c] = J[..., c] * t + B[c] * (1.0 - t)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def lowlight(img: np.ndarray, s: float) -> np.ndarray:
    """img: uint8 RGB. s in [0,1]: 0=unchanged, 1=very dark/low-contrast/noisy."""
    J = img.astype(np.float32) / 255.0
    gain = 1.0 - 0.85 * s          # down to 15% brightness
    gamma = 1.0 + 1.5 * s          # darken mid-tones
    contrast = 1.0 - 0.5 * s       # compress contrast toward mid-grey
    out = np.power(np.clip(J * gain, 0, 1), gamma)
    out = (out - 0.5) * contrast + 0.5 * gain
    noise_sigma = 0.02 * s
    if noise_sigma > 0:
        rng = np.random.default_rng(0)
        out = out + rng.normal(0, noise_sigma, out.shape).astype(np.float32)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


DEGRADERS = {"underwater": underwater, "lowlight": lowlight}
