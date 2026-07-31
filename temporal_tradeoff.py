"""Improvement B, done properly. A low-pass filter trivially lowers frame-to-frame
difference; the real question is the flicker/lag trade-off on sequences that contain
GENUINE depth change. We use the clean per-frame prediction f(unjittered frame_t) as the
true trajectory, add photometric jitter, and ask each smoother to recover it.

Metrics (scale/shift-invariant, per frame):
  tracking = mean_t rmse_n(smoothed_t, clean_t)   -> low = jitter removed AND motion kept
  flicker  = mean_t rmse_n(smoothed_t, smoothed_{t-1})
Also a step experiment: 15 frames of scene A then 15 of scene B -> lag (frames) for the
smoother to cross halfway to B.
"""
import glob, numpy as np, cv2
from PIL import Image
import da2, metrics, plot

def load_rgb(p): return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)

def jitter(rgb, rng):
    f = rgb.astype(np.float32) * rng.uniform(0.9, 1.1) + rng.uniform(-8, 8)
    f = f + rng.normal(0, 4, f.shape)
    return np.clip(f, 0, 255).astype(np.uint8)

def predict(frames, jit):
    rng = np.random.default_rng(0)
    return [da2.predict_disparity(Image.fromarray(jitter(fr, rng) if jit else fr)) for fr in frames]

# --- smoothers (all operate blind on the noisy sequence) ---
def ema(seq, alpha):
    b = seq[0].copy(); o = [b.copy()]
    for i in range(1, len(seq)):
        b = alpha * metrics.align_affine(seq[i], b) + (1 - alpha) * b
        o.append(b.copy())
    return o

def window(seq, K, reducer):
    o = []
    for i in range(len(seq)):
        w = seq[max(0, i - K + 1):i + 1]; ref = w[-1]
        al = np.stack([metrics.align_affine(x, ref) for x in w])
        o.append(reducer(al, axis=0))
    return o

def seq_metrics(sm, clean):
    track = np.mean([metrics.compare(sm[t], clean[t])["rmse_n"] for t in range(len(clean))])
    flick = np.mean([metrics.compare(sm[t], sm[t - 1])["rmse_n"] for t in range(1, len(sm))])
    return float(track), float(flick)

def run_tradeoff():
    frames = [load_rgb(p) for p in sorted(glob.glob("data/mp4/burst/b_*.png"))][:24]
    clean = predict(frames, jit=False)
    noisy = predict(frames, jit=True)
    print(f"[tradeoff] {len(frames)} real-motion frames")
    rows = []
    for a in [1.0, 0.8, 0.65, 0.5, 0.35, 0.2]:
        t, f = seq_metrics(ema(noisy, a), clean)
        rows.append((f"EMA a={a}", t, f)); print(f"  EMA a={a}: track={t:.4f} flick={f:.4f}")
    for K in [2, 3, 5]:
        t, f = seq_metrics(window(noisy, K, np.mean), clean)
        rows.append((f"box K={K}", t, f)); print(f"  box K={K}: track={t:.4f} flick={f:.4f}")
    for K in [3, 5]:
        t, f = seq_metrics(window(noisy, K, np.median), clean)
        rows.append((f"median K={K}", t, f)); print(f"  median K={K}: track={t:.4f} flick={f:.4f}")
    # trade-off scatter: flicker (x) vs tracking error (y)
    ema_pts = [(r[2], r[1]) for r in rows if r[0].startswith("EMA")]
    box_pts = [(r[2], r[1]) for r in rows if r[0].startswith("box")]
    med_pts = [(r[2], r[1]) for r in rows if r[0].startswith("median")]
    plot.line_chart(
        [{"x": [p[0] for p in ema_pts], "y": [p[1] for p in ema_pts], "label": "EMA (alpha sweep)", "color": 2},
         {"x": [p[0] for p in box_pts], "y": [p[1] for p in box_pts], "label": "box average", "color": 1, "marker": True},
         {"x": [p[0] for p in med_pts], "y": [p[1] for p in med_pts], "label": "median", "color": 3, "marker": True}],
        "flicker (rmse_n, lower=smoother)", "tracking error vs clean (lower=better)",
        "Improvement B: flicker/tracking trade-off (real motion)",
        "outputs/curve_temporal_tradeoff.png")
    return rows

def run_step():
    A = load_rgb(sorted(glob.glob("data/mp4/even_02_*.png"))[0])
    B = load_rgb(sorted(glob.glob("data/mp4/even_06_*.png"))[0])
    frames = [A] * 12 + [B] * 12
    noisy = predict(frames, jit=True)
    DA = da2.predict_disparity(Image.fromarray(A))
    DB = da2.predict_disparity(Image.fromarray(B))
    print("\n[step] lag (frames to cross halfway to B) after a real depth step at t=12")
    for a in [1.0, 0.8, 0.65, 0.5, 0.35, 0.2]:
        sm = ema(noisy, a)
        lag = None
        for t in range(12, len(sm)):
            eA = metrics.compare(sm[t], DA)["rmse_n"]; eB = metrics.compare(sm[t], DB)["rmse_n"]
            if eB < eA:
                lag = t - 12; break
        print(f"  EMA a={a}: lag={lag} frames")

if __name__ == "__main__":
    run_tradeoff()
    run_step()
