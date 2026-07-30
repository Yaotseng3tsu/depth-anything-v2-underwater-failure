"""Improvement B: temporal smoothing (EMA) against the temporal-inconsistency
failure. Controlled test: geometry is held constant, only photometric jitter
(brightness + sensor noise) varies frame to frame, so the *true* relative depth
is constant (= prediction on the un-jittered frame). Any variation in the
per-frame prediction is pure model instability (flicker). EMA should reduce
both the flicker AND the error toward the stable truth."""
import glob, numpy as np, cv2
from PIL import Image
import da2, metrics

def load_rgb(p): return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)

def jitter(rgb, rng):
    f = rgb.astype(np.float32)
    f = f * rng.uniform(0.9, 1.1) + rng.uniform(-8, 8)          # brightness/gain
    f = f + rng.normal(0, 4, f.shape)                            # sensor noise
    return np.clip(f, 0, 255).astype(np.uint8)

def run(frame_path, tag, K=15, alpha=0.5):
    rgb = load_rgb(frame_path)
    D0 = da2.predict_disparity(Image.fromarray(rgb))             # stable truth
    rng = np.random.default_rng(0)
    preds = [da2.predict_disparity(Image.fromarray(jitter(rgb, rng))) for _ in range(K)]

    # baseline: independent per-frame
    base_flicker = [metrics.compare(preds[i], preds[i-1])["rmse_n"] for i in range(1, K)]
    base_err = [metrics.compare(p, D0)["rmse_n"] for p in preds]

    # EMA smoothing in the aligned-disparity domain
    ema = preds[0].copy()
    ema_seq = [ema.copy()]
    for i in range(1, K):
        a = metrics.align_affine(preds[i], ema)                 # align to running estimate
        ema = alpha * a + (1 - alpha) * ema
        ema_seq.append(ema.copy())
    ema_flicker = [metrics.compare(ema_seq[i], ema_seq[i-1])["rmse_n"] for i in range(1, K)]
    ema_err = [metrics.compare(e, D0)["rmse_n"] for e in ema_seq]

    print(f"[{tag}] flicker  base={np.mean(base_flicker):.4f}  EMA={np.mean(ema_flicker):.4f}"
          f"   ({100*(1-np.mean(ema_flicker)/np.mean(base_flicker)):.0f}% lower)")
    print(f"[{tag}] err2GT   base={np.mean(base_err):.4f}  EMA={np.mean(ema_err):.4f}")
    return {"tag": tag,
            "flicker_base": float(np.mean(base_flicker)), "flicker_ema": float(np.mean(ema_flicker)),
            "err_base": float(np.mean(base_err)), "err_ema": float(np.mean(ema_err))}

if __name__ == "__main__":
    for tag, patt in [("mp4_turbid", "data/mp4/even_05_*.png"),
                      ("mkv_clear", "data/mkv/even_03_*.png")]:
        run(glob.glob(patt)[0], tag)
