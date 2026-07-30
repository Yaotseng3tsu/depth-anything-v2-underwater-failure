"""Consolidated Step 4 (failure analysis) + Step 5 (improvement) driver.

Protocol (no depth GT needed): clean-ish real ROV frames B_i give a pseudo
ground truth D0_i = model(B_i). We degrade B_i with a controllable strength s
(underwater / low-light), predict, and measure the scale/shift-invariant drift
from D0_i. Growing drift = failure. We overlay the same curve WITH each
preprocessing front-end to read off the improvement.

Metrics: delta1 (higher=better), rmse_n (normalised disparity RMSE, lower=better).

Generates every figure/number used in the report.
"""
from __future__ import annotations
import os, glob, json, csv
import numpy as np
import cv2
from PIL import Image

import da2, degrade, metrics, preprocess as P, plot

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
STR = [0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90]

VARIANTS = {  # name -> preprocessing fn
    "baseline":  lambda x: x,
    "+dehaze":   lambda x: P.enhance(x, dehaze=True,  white_balance=False, clahe=False),
    "+wb+clahe": lambda x: P.enhance(x, dehaze=False, white_balance=True,  clahe=True),
}
COLOR = {"baseline": 1, "+dehaze": 2, "+wb+clahe": 3}


def load_rgb(p): return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)


# ---------- degradation sweeps ----------
def sweep(bases, kind, variants):
    per = {v: {"delta1": [[] for _ in STR], "rmse_n": [[] for _ in STR]} for v in variants}
    for bi, rgb in enumerate(bases):
        d0 = da2.predict_disparity(Image.fromarray(rgb))
        dist_g = degrade.build_distance(rgb.shape[:2], "gradient")  # model-INDEPENDENT D
        for si, s in enumerate(STR):
            deg = (degrade.underwater(rgb, s, dist=dist_g) if kind == "underwater"
                   else degrade.lowlight(rgb, s))
            for v in variants:
                dd = da2.predict_disparity(Image.fromarray(VARIANTS[v](deg)))
                m = metrics.compare(dd, d0)
                per[v]["delta1"][si].append(m["delta1"])
                per[v]["rmse_n"][si].append(m["rmse_n"])
        print(f"  [{kind}] base {bi+1}/{len(bases)}")
    res = {}
    for v in variants:
        res[v] = {met: {"mean": [float(np.mean(x)) for x in per[v][met]],
                        "std":  [float(np.std(x)) for x in per[v][met]]}
                  for met in ("delta1", "rmse_n")}
    return res


def plot_sweep(res, kind, variants):
    for met, ylab in [("delta1", "delta<1.25  (higher = better)"),
                      ("rmse_n", "normalised disparity RMSE  (lower = better)")]:
        series = [{"x": STR, "y": res[v][met]["mean"], "label": v, "color": COLOR[v]}
                  for v in variants]
        plot.line_chart(series, f"{kind} degradation strength  s", ylab,
                        f"{kind}: depth robustness vs. degradation",
                        f"{OUT}/curve_{kind}_{met}.png")


# ---------- qualitative ----------
def qualitative_real(frame_path, tag):
    rgb = load_rgb(frame_path)
    enh = P.enhance(rgb, dehaze=True, white_balance=False, clahe=False)
    d_o = da2.colorize(da2.predict_disparity(Image.fromarray(rgb)))
    d_e = da2.colorize(da2.predict_disparity(Image.fromarray(enh)))
    H, W = rgb.shape[:2]
    b = lambda x: cv2.cvtColor(cv2.resize(x, (W, H)), cv2.COLOR_RGB2BGR)
    panel = np.hstack([b(rgb), b(enh), b(d_o), b(d_e)])
    for i, t in enumerate(["original", "dehazed", "depth(original)", "depth(dehazed)"]):
        cv2.putText(panel, t, (i*W+12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0,255,255), 3)
    cv2.imwrite(f"{OUT}/qual_{tag}.png", panel); print("wrote qual_"+tag)


def synth_montage(base_rgb, tag, s=0.75):
    d0 = da2.predict_disparity(Image.fromarray(base_rgb))
    dist_g = degrade.build_distance(base_rgb.shape[:2], "gradient")  # model-independent D
    deg = degrade.underwater(base_rgb, s, dist=dist_g)
    fix = P.enhance(deg, dehaze=True, white_balance=False, clahe=False)
    imgs = [base_rgb, deg, da2.colorize(d0),
            da2.colorize(da2.predict_disparity(Image.fromarray(deg))),
            da2.colorize(da2.predict_disparity(Image.fromarray(fix)))]
    H, W = base_rgb.shape[:2]
    b = lambda x: cv2.cvtColor(cv2.resize(x, (W, H)), cv2.COLOR_RGB2BGR)
    panel = np.hstack([b(x) for x in imgs])
    for i, t in enumerate(["clean base", f"underwater s={s}", "depth(clean)=GT",
                           "depth(degraded)", "depth(deg+dehaze)"]):
        cv2.putText(panel, t, (i*W+10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2)
    cv2.imwrite(f"{OUT}/synth_{tag}.png", panel); print("wrote synth_"+tag)


# ---------- temporal smoothing (improvement B) ----------
def jitter(rgb, rng):
    f = rgb.astype(np.float32) * rng.uniform(0.9, 1.1) + rng.uniform(-8, 8)
    f = f + rng.normal(0, 4, f.shape)
    return np.clip(f, 0, 255).astype(np.uint8)


def temporal(frame_path, tag, K=15, alpha=0.5):
    rgb = load_rgb(frame_path)
    D0 = da2.predict_disparity(Image.fromarray(rgb))
    rng = np.random.default_rng(0)
    preds = [da2.predict_disparity(Image.fromarray(jitter(rgb, rng))) for _ in range(K)]
    base_flk = [metrics.compare(preds[i], preds[i-1])["rmse_n"] for i in range(1, K)]
    # EMA
    ema = preds[0].copy(); seq = [ema.copy()]
    for i in range(1, K):
        ema = alpha * metrics.align_affine(preds[i], ema) + (1 - alpha) * ema
        seq.append(ema.copy())
    ema_flk = [metrics.compare(seq[i], seq[i-1])["rmse_n"] for i in range(1, K)]
    # per-pixel temporal std maps (aligned to D0), baseline vs EMA
    al_base = np.stack([metrics.align_affine(p, D0) for p in preds])
    al_ema = np.stack([metrics.align_affine(e, D0) for e in seq])
    std_b, std_e = al_base.std(0), al_ema.std(0)
    vmax = np.percentile(std_b, 99) + 1e-6
    hb = cv2.applyColorMap(np.clip(std_b/vmax*255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    he = cv2.applyColorMap(np.clip(std_e/vmax*255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    cv2.putText(hb, "per-pixel flicker: baseline", (12,34), cv2.FONT_HERSHEY_SIMPLEX,0.9,(255,255,255),2)
    cv2.putText(he, "per-pixel flicker: +EMA", (12,34), cv2.FONT_HERSHEY_SIMPLEX,0.9,(255,255,255),2)
    cv2.imwrite(f"{OUT}/temporal_std_{tag}.png", np.hstack([hb, he]))
    print(f"[{tag}] flicker base={np.mean(base_flk):.4f} EMA={np.mean(ema_flk):.4f}")
    return {"tag": tag, "flicker_base": float(np.mean(base_flk)),
            "flicker_ema": float(np.mean(ema_flk))}


def depthsource_control(bases):
    """Anti-circularity control: the turbidity failure curve for three choices of
    the degradation's depth map D -- a fixed gradient (independent of the net), a
    uniform medium, and the model's own prediction f(B). If all three fall, the
    result does not depend on how D is obtained."""
    modes = ["gradient", "uniform", "model"]
    labels = {"gradient": "D = fixed gradient (independent)",
              "uniform": "D = uniform medium", "model": "D = model f(B)"}
    colors = {"gradient": 2, "uniform": 4, "model": 1}
    acc = {m: [[] for _ in STR] for m in modes}
    for rgb in bases:
        d0 = da2.predict_disparity(Image.fromarray(rgb))
        dmaps = {"gradient": degrade.build_distance(rgb.shape[:2], "gradient"),
                 "uniform": degrade.build_distance(rgb.shape[:2], "uniform"),
                 "model": degrade.build_distance(rgb.shape[:2], "model", disp=d0)}
        for m in modes:
            for si, s in enumerate(STR):
                deg = degrade.underwater(rgb, s, dist=dmaps[m])
                dd = da2.predict_disparity(Image.fromarray(deg))
                acc[m][si].append(metrics.compare(dd, d0)["delta1"])
    means = {m: [float(np.mean(x)) for x in acc[m]] for m in modes}
    series = [{"x": STR, "y": means[m], "label": labels[m], "color": colors[m]} for m in modes]
    plot.line_chart(series, "turbidity strength s", "delta<1.25 (higher=better)",
                    "Turbidity failure does not depend on the choice of D",
                    f"{OUT}/curve_depthsource.png")
    print("depth-source control delta1:", {m: [round(v, 3) for v in means[m]] for m in means})
    return means


def main():
    bases = [load_rgb(p) for p in sorted(glob.glob("data/mkv/even_*.png"))]
    print(f"{len(bases)} base frames")
    results = {"strengths": STR, "n_bases": len(bases)}

    print("== depth-source control (anti-circularity) ==")
    results["depthsource"] = depthsource_control(bases)

    print("== underwater sweep =="); uw = sweep(bases, "underwater", list(VARIANTS))
    plot_sweep(uw, "underwater", list(VARIANTS)); results["underwater"] = uw

    print("== lowlight sweep ==");  ll = sweep(bases, "lowlight", ["baseline", "+dehaze"])
    plot_sweep(ll, "lowlight", ["baseline", "+dehaze"]); results["lowlight"] = ll

    for k in ["02", "05"]:
        fs = glob.glob(f"data/mp4/even_{k}_*.png")
        if fs: qualitative_real(fs[0], f"mp4_{k}")
    synth_montage(bases[3], "mkv_03", s=0.75)

    tc = [temporal(glob.glob(p)[0], t) for t, p in
          [("mp4_turbid", "data/mp4/even_05_*.png"), ("mkv_clear", "data/mkv/even_03_*.png")]]
    results["temporal"] = tc
    # flicker bar chart
    plot.grouped_bar([t["tag"] for t in tc],
                     [{"label": "baseline", "values": [t["flicker_base"] for t in tc], "color": 1},
                      {"label": "+EMA smoothing", "values": [t["flicker_ema"] for t in tc], "color": 2}],
                     "temporal flicker (rmse_n, lower=better)",
                     "Improvement B: temporal smoothing reduces flicker",
                     f"{OUT}/bar_temporal.png")

    with open(f"{OUT}/results_failure.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(f"{OUT}/curves.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["degradation","variant","metric",*[f"s={s}" for s in STR]])
        for kind, r in [("underwater", uw), ("lowlight", ll)]:
            for v in r:
                for met in ("delta1", "rmse_n"):
                    w.writerow([kind, v, met, *[f"{x:.4f}" for x in r[v][met]["mean"]]])
    print("done ->", OUT)


if __name__ == "__main__":
    main()
