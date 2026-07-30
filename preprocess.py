"""Preprocessing = our IMPROVEMENT: a lightweight underwater-image correction
applied *before* depth estimation, to restore contrast/colour the network relies
on. No retraining, no extra network -- a classical, fast, drop-in front-end.

Pipeline:
  1. Gray-World / Shades-of-Grey white balance  -> removes the blue-green cast
  2. CLAHE on the L channel (LAB)               -> restores local contrast lost
                                                   to backscatter/haze
  3. mild per-channel gain (optional)           -> lifts the strongly attenuated
                                                   red channel
"""
from __future__ import annotations
import numpy as np
import cv2


def _shades_of_grey_wb(rgb: np.ndarray, p: float = 6.0) -> np.ndarray:
    f = rgb.astype(np.float32)
    means = (np.mean(f ** p, axis=(0, 1))) ** (1.0 / p)   # Minkowski norm
    gray = means.mean()
    gains = gray / np.clip(means, 1e-6, None)
    gains = np.clip(gains, 0.5, 3.0)
    return np.clip(f * gains, 0, 255).astype(np.uint8)


def _clahe_lab(rgb: np.ndarray, clip: float = 2.5, grid: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def dehaze_udcp(rgb: np.ndarray, omega: float = 0.9, sz: int = 15,
                t0: float = 0.15) -> np.ndarray:
    """Underwater Dark Channel Prior dehazing.

    Removes the distance-dependent backscatter veil that the depth network
    misreads as depth. Because red is heavily attenuated underwater, the dark
    channel is taken over the Green/Blue channels only (the UDCP variant).
    On a clean (haze-free) image the transmission is ~1, so this is close to
    the identity -- it acts only where there is veiling."""
    I = rgb.astype(np.float32) / 255.0
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (sz, sz))
    gb = np.min(I[..., 1:3], axis=2)                 # G,B dark channel source
    dark = cv2.erode(gb, k)
    # background/veiling light B: brightest 0.1% of the dark channel
    n = max(1, dark.size // 1000)
    idx = np.argpartition(dark.reshape(-1), -n)[-n:]
    Bl = I.reshape(-1, 3)[idx].mean(axis=0)
    Bl = np.clip(Bl, 1e-3, None)
    # transmission from the G,B normalised dark channel
    normgb = np.min((I / Bl)[..., 1:3], axis=2)
    t = 1.0 - omega * cv2.erode(normgb, k)
    t = cv2.blur(t, (sz * 2 + 1, sz * 2 + 1))         # cheap edge-preserving-ish refine
    t = np.clip(t, t0, 1.0)[..., None]
    J = (I - Bl) / t + Bl
    return (np.clip(J, 0, 1) * 255).astype(np.uint8)


def enhance(rgb: np.ndarray, dehaze: bool = True, white_balance: bool = True,
            clahe: bool = True) -> np.ndarray:
    """Full underwater front-end: dehaze -> white-balance -> CLAHE.
    rgb: uint8 RGB HxWx3 -> corrected uint8 RGB."""
    out = rgb
    if dehaze:
        out = dehaze_udcp(out)
    if white_balance:
        out = _shades_of_grey_wb(out)
    if clahe:
        out = _clahe_lab(out)
    return out
