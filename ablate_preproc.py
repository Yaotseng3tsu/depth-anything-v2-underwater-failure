"""Quick ablation: which preprocessing restores depth best under strong
synthetic underwater degradation? Error is measured against the clean
prediction D0 (pseudo-GT). Also emits a visual on a real turbid mp4 frame."""
import glob, cv2, numpy as np
from PIL import Image
import da2, degrade, metrics, preprocess as P

def load_rgb(p): return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)

bases = [load_rgb(p) for p in sorted(glob.glob("data/mkv/even_*.png"))]

variants = {
    "none":            lambda x: x,
    "dehaze":          lambda x: P.enhance(x, dehaze=True,  white_balance=False, clahe=False),
    "wb+clahe":        lambda x: P.enhance(x, dehaze=False, white_balance=True,  clahe=True),
    "dehaze+wb+clahe": lambda x: P.enhance(x, dehaze=True,  white_balance=True,  clahe=True),
}

for s in [0.6, 0.8]:
    print(f"\n=== strong underwater s={s} (mean over {len(bases)} bases) ===")
    agg = {k: {"delta1": [], "rmse_n": []} for k in variants}
    for rgb in bases:
        d0 = da2.predict_disparity(Image.fromarray(rgb))
        dist_g = degrade.build_distance(rgb.shape[:2], "gradient")  # model-independent D
        deg = degrade.underwater(rgb, s, dist=dist_g)
        for k, fn in variants.items():
            dd = da2.predict_disparity(Image.fromarray(fn(deg)))
            m = metrics.compare(dd, d0)
            agg[k]["delta1"].append(m["delta1"])
            agg[k]["rmse_n"].append(m["rmse_n"])
    for k in variants:
        d1 = np.mean(agg[k]["delta1"]); rm = np.mean(agg[k]["rmse_n"])
        print(f"  {k:16s}  delta1={d1:.3f} (higher better)   rmse_n={rm:.3f} (lower better)")

# visual on a real turbid frame
f = glob.glob("data/mp4/even_05_*.png")[0]
rgb = load_rgb(f)
cols = [rgb]
labels = ["original"]
for k, fn in variants.items():
    if k == "none":
        continue
    cols.append(fn(rgb)); labels.append(k)
H, W = rgb.shape[:2]
depth_row = [da2.colorize(da2.predict_disparity(Image.fromarray(c))) for c in cols]
def b(x): return cv2.cvtColor(cv2.resize(x, (W, H)), cv2.COLOR_RGB2BGR)
top = np.hstack([b(c) for c in cols])
bot = np.hstack([b(d) for d in depth_row])
panel = np.vstack([top, bot])
for i, t in enumerate(labels):
    cv2.putText(panel, t, (i*W+12, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,255), 3)
cv2.imwrite("outputs/ablate_real_mp4.png", panel)
print("\nwrote outputs/ablate_real_mp4.png")
