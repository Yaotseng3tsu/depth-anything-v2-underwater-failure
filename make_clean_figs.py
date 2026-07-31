"""Clean (annotation-free) original|depth panels for Fig.6 (external clip) and
Fig.7 (calm-surface reflection, single frame)."""
import glob, cv2, numpy as np
from PIL import Image
import da2

def load_rgb(p): return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)

def orig_depth(frame, out):
    rgb = load_rgb(frame); H, W = rgb.shape[:2]
    d = da2.colorize(da2.predict_disparity(Image.fromarray(rgb)))
    d = cv2.cvtColor(cv2.resize(d, (W, H)), cv2.COLOR_RGB2BGR)
    left = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(out, np.hstack([left, d]))
    print("wrote", out)

orig_depth(glob.glob("data/mkv/even_02_*.png")[0], "outputs/failext_mkv_02.png")
orig_depth(glob.glob("data/mkv/even_01_*.png")[0], "outputs/fig_reflection.png")
