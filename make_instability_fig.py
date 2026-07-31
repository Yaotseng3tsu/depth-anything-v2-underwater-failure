"""Failure-4 spatial diagnostic: WHERE is the prediction photometrically unstable?
Per-pixel std of depth across K photometric-jitter copies (geometry fixed), on a real
turbid frame. Perceptually-uniform MAGMA colormap + colorbar. Bright = more unstable."""
import glob, numpy as np, cv2
from PIL import Image
import da2, metrics

def load_rgb(p): return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
def jitter(rgb, rng):
    f = rgb.astype(np.float32) * rng.uniform(0.9, 1.1) + rng.uniform(-8, 8)
    return np.clip(f + rng.normal(0, 4, f.shape), 0, 255).astype(np.uint8)

frame = load_rgb(sorted(glob.glob("data/mp4/even_05_*.png"))[0])
H, W = frame.shape[:2]
D0 = da2.predict_disparity(Image.fromarray(frame))
rng = np.random.default_rng(0)
preds = [metrics.align_affine(da2.predict_disparity(Image.fromarray(jitter(frame, rng))), D0)
         for _ in range(15)]
std = np.stack(preds).std(0)
vmax = np.percentile(std, 99) + 1e-6
heat = cv2.applyColorMap(np.clip(std / vmax * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_MAGMA)

# vertical colorbar (magma), high at top
cbar = cv2.applyColorMap(np.linspace(255, 0, H).astype(np.uint8)[:, None].repeat(46, 1),
                         cv2.COLORMAP_MAGMA)
cv2.putText(cbar, "hi", (4, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
cv2.putText(cbar, "lo", (4, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

left = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
cv2.putText(left, "original", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
cv2.putText(heat, "per-pixel instability", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
sep = np.full((H, 8, 3), 255, np.uint8)
cv2.imwrite("outputs/fig_instability.png", np.hstack([left, sep, heat, sep, cbar]))
print("wrote outputs/fig_instability.png")
