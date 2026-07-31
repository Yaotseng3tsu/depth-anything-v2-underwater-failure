"""Characterize how the model treats the calm-surface mirror reflection:
original | depth, for a few external frames, so we can see whether the virtual
(reflected) ROV is ignored as background or placed at a wrong depth."""
import glob, cv2, numpy as np
from PIL import Image
import da2

def load_rgb(p): return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)

rows = []
for k in ["00", "01", "03"]:
    fs = glob.glob(f"data/mkv/even_{k}_*.png")
    if not fs:
        continue
    rgb = load_rgb(fs[0]); H, W = rgb.shape[:2]
    disp = da2.predict_disparity(Image.fromarray(rgb))
    dcol = cv2.cvtColor(cv2.resize(da2.colorize(disp), (W, H)), cv2.COLOR_RGB2BGR)
    left = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.putText(left, f"external {k}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
    rows.append(np.hstack([left, dcol]))
h = min(r.shape[0] for r in rows); rows = [cv2.resize(r, (int(r.shape[1]*h/r.shape[0]), h)) for r in rows]
cv2.imwrite("outputs/reflection_probe.png", np.vstack(rows))
print("wrote outputs/reflection_probe.png")
