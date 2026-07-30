"""Does the failure curve depend on WHERE the degradation's depth map D comes from?
Compare three model-independent vs model-derived choices of D for the turbidity
sweep, to rule out circularity. Pseudo-GT is f(B) in all cases (robustness view)."""
import glob, numpy as np, cv2
from PIL import Image
import da2, degrade, metrics

STR = [0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90]
def load_rgb(p): return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
bases = [load_rgb(p) for p in sorted(glob.glob("data/mkv/even_*.png"))]

modes = ["gradient", "uniform", "model"]
res = {m: [[] for _ in STR] for m in modes}
for rgb in bases:
    d0 = da2.predict_disparity(Image.fromarray(rgb))
    shape = rgb.shape[:2]
    dmaps = {"gradient": degrade.build_distance(shape, "gradient"),
             "uniform":  degrade.build_distance(shape, "uniform"),
             "model":    degrade.build_distance(shape, "model", disp=d0)}
    for m in modes:
        for si, s in enumerate(STR):
            deg = degrade.underwater(rgb, s, dist=dmaps[m])
            dd = da2.predict_disparity(Image.fromarray(deg))
            res[m][si].append(metrics.compare(dd, d0)["delta1"])

print("s        " + "  ".join(f"{s:>5.2f}" for s in STR))
for m in modes:
    means = [np.mean(x) for x in res[m]]
    print(f"{m:8s} " + "  ".join(f"{v:5.3f}" for v in means))
