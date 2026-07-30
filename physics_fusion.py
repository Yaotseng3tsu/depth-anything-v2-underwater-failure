"""Improvement A (proper): physics-informed fusion.

Idea: the backscatter veil the network misreads is physically MONOTONIC in
distance (transmission t=exp(-b*D) falls with distance). So the veil is a
disguised distance cue. We estimate t BLINDLY from the degraded image (UDCP dark
channel over G,B -- the fusion never sees the ground truth), turn it into a
relative nearness prior, affine-align it to the network's own (degraded) output,
and fuse. This injects an independent distance cue that survives turbidity.

Fairness: the fusion is blind (uses only the degraded image). We test it under
*physically consistent* turbidity, i.e. the veil is scaled by the scene depth
(here the clean prediction D0) so that, as in reality, far regions are veiled
more -- the regime where a physics cue is available. We also test the arbitrary
gradient veil as a boundary case.
"""
from __future__ import annotations
import glob, numpy as np, cv2
from PIL import Image
import da2, degrade, metrics

def load_rgb(p): return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)

def transmission_udcp(rgb, omega=0.9, sz=15, t0=0.1):
    """Blind transmission estimate (0..1). near=high, far=low."""
    I = rgb.astype(np.float32) / 255.0
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (sz, sz))
    gb = np.min(I[..., 1:3], axis=2)
    n = max(1, cv2.erode(gb, k).size // 1000)
    idx = np.argpartition(cv2.erode(gb, k).reshape(-1), -n)[-n:]
    Bl = np.clip(I.reshape(-1, 3)[idx].mean(0), 1e-3, None)
    normgb = np.min((I / Bl)[..., 1:3], axis=2)
    t = 1.0 - omega * cv2.erode(normgb, k)
    t = cv2.blur(t, (sz * 2 + 1, sz * 2 + 1))
    return np.clip(t, t0, 1.0)

def fuse(D_model, rgb_degraded, w):
    """Blind fusion: align the transmission prior to the model's degraded output
    (NOT to any ground truth) and blend."""
    t = transmission_udcp(rgb_degraded)
    prior = (t - t.min()) / max(t.max() - t.min(), 1e-6)     # nearness in [0,1]
    a = metrics.align_affine(prior, D_model)                 # blind affine to D_model
    return (1.0 - w) * D_model + w * a

def fuse_adaptive(D_model, rgb_degraded, wmax=0.6, win=25):
    """Spatially-adaptive blind fusion: trust the transmission prior MORE where
    the image is low-contrast (veiled -> the network is unreliable there)."""
    t = transmission_udcp(rgb_degraded)
    prior = (t - t.min()) / max(t.max() - t.min(), 1e-6)
    a = metrics.align_affine(prior, D_model)
    lum = cv2.cvtColor(rgb_degraded, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    m = cv2.blur(lum, (win, win))
    var = cv2.blur(lum * lum, (win, win)) - m * m
    con = np.sqrt(np.clip(var, 0, None))
    con = (con - con.min()) / max(con.max() - con.min(), 1e-6)   # 0=flat,1=textured
    wmap = wmax * (1.0 - con)                                     # low contrast -> high weight
    return (1.0 - wmap) * D_model + wmap * a

def evaluate_adaptive(veil_mode, strengths, wmax=0.6):
    bases = [load_rgb(p) for p in sorted(glob.glob("data/mkv/even_*.png"))]
    print(f"\n=== ADAPTIVE veil='{veil_mode}' wmax={wmax} ===")
    for s in strengths:
        b, f = [], []
        for rgb in bases:
            d0 = da2.predict_disparity(Image.fromarray(rgb))
            dist = degrade.build_distance(rgb.shape[:2], veil_mode, disp=d0)
            deg = degrade.underwater(rgb, s, dist=dist)
            D_deg = da2.predict_disparity(Image.fromarray(deg))
            b.append(metrics.compare(D_deg, d0)["delta1"])
            f.append(metrics.compare(fuse_adaptive(D_deg, deg, wmax), d0)["delta1"])
        print(f"s={s}: baseline={np.mean(b):.3f}  adaptive={np.mean(f):.3f}  "
              f"delta={np.mean(f)-np.mean(b):+.3f}")

def evaluate(veil_mode, weights, strengths):
    bases = [load_rgb(p) for p in sorted(glob.glob("data/mkv/even_*.png"))]
    print(f"\n=== veil='{veil_mode}' ===")
    for s in strengths:
        row = {"baseline": []}
        row.update({f"fuse_w{w}": [] for w in weights})
        for rgb in bases:
            d0 = da2.predict_disparity(Image.fromarray(rgb))
            dist = degrade.build_distance(rgb.shape[:2], veil_mode, disp=d0)
            deg = degrade.underwater(rgb, s, dist=dist)
            D_deg = da2.predict_disparity(Image.fromarray(deg))
            row["baseline"].append(metrics.compare(D_deg, d0)["delta1"])
            for w in weights:
                Df = fuse(D_deg, deg, w)
                row[f"fuse_w{w}"].append(metrics.compare(Df, d0)["delta1"])
        out = {k: round(float(np.mean(v)), 3) for k, v in row.items()}
        print(f"s={s}: " + "  ".join(f"{k}={v}" for k, v in out.items()))

import plot
STR = [0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90]
WMAX = 0.5

def improvement_curve():
    """Improvement A evidence: baseline vs blind adaptive physics fusion under
    physically-consistent turbidity, plus the arbitrary-gradient boundary."""
    bases = [load_rgb(p) for p in sorted(glob.glob("data/mkv/even_*.png"))]
    base_m = [[] for _ in STR]; fuse_m = [[] for _ in STR]
    dboundary = [[] for _ in STR]                       # fusion - baseline on gradient veil
    for rgb in bases:
        d0 = da2.predict_disparity(Image.fromarray(rgb))
        dm = degrade.build_distance(rgb.shape[:2], "model", disp=d0)
        dg = degrade.build_distance(rgb.shape[:2], "gradient")
        for si, s in enumerate(STR):
            deg = degrade.underwater(rgb, s, dist=dm)
            Dd = da2.predict_disparity(Image.fromarray(deg))
            base_m[si].append(metrics.compare(Dd, d0)["delta1"])
            fuse_m[si].append(metrics.compare(fuse_adaptive(Dd, deg, WMAX), d0)["delta1"])
            degg = degrade.underwater(rgb, s, dist=dg)
            Ddg = da2.predict_disparity(Image.fromarray(degg))
            bg = metrics.compare(Ddg, d0)["delta1"]
            dboundary[si].append(metrics.compare(fuse_adaptive(Ddg, degg, WMAX), d0)["delta1"] - bg)
    bm = [float(np.mean(x)) for x in base_m]
    fm = [float(np.mean(x)) for x in fuse_m]
    bd = [float(np.mean(x)) for x in dboundary]
    plot.line_chart(
        [{"x": STR, "y": bm, "label": "baseline (no fusion)", "color": 1},
         {"x": STR, "y": fm, "label": "+ physics fusion (ours)", "color": 2}],
        "turbidity strength s", "delta<1.25 (higher = better)",
        "Improvement A: blind physics fusion under realistic turbidity",
        "outputs/curve_fusion.png")
    print("baseline(model):", [round(v, 3) for v in bm])
    print("+fusion(model): ", [round(v, 3) for v in fm])
    print("gain(model):    ", [round(f - b, 3) for f, b in zip(fm, bm)])
    print("BOUNDARY gain on arbitrary gradient veil:", [round(v, 3) for v in bd])

def qual_fusion_real(frame_path, tag):
    """Qualitative fusion on a real turbid frame (veil is genuinely depth-coupled)."""
    rgb = load_rgb(frame_path)
    D = da2.predict_disparity(Image.fromarray(rgb))
    Df = fuse_adaptive(D, rgb, WMAX)
    H, W = rgb.shape[:2]
    b = lambda x: cv2.cvtColor(cv2.resize(x, (W, H)), cv2.COLOR_RGB2BGR)
    panel = np.hstack([b(rgb), b(da2.colorize(D)), b(da2.colorize(Df))])
    for i, t in enumerate(["original (real turbid)", "depth: baseline", "depth: + physics fusion"]):
        cv2.putText(panel, t, (i*W+12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0,255,255), 3)
    cv2.imwrite(f"outputs/qual_fusion_{tag}.png", panel)
    print("wrote outputs/qual_fusion_"+tag)

if __name__ == "__main__":
    improvement_curve()
    qual_fusion_real(sorted(glob.glob("data/mp4/even_*.png"))[5], "mp4")
