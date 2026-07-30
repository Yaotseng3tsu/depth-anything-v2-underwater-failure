"""Generate .xbb bounding-box sidecars for PNG figures so that
(u)pLaTeX + dvipdfmx can size them without shell-escape/extractbb.
Assumes 72 dpi (1 px = 1 bp); absolute size is irrelevant because the
report scales every figure with width=\\textwidth/\\linewidth."""
import glob, os
from PIL import Image

for p in glob.glob("../report/figures/*.png"):
    w, h = Image.open(p).size
    xbb = os.path.splitext(p)[0] + ".xbb"
    with open(xbb, "w") as f:
        f.write(f"%%Title: {os.path.basename(p)}\n")
        f.write("%%Creator: make_xbb.py\n")
        f.write(f"%%BoundingBox: 0 0 {w} {h}\n")
        f.write(f"%%HiResBoundingBox: 0.000000 0.000000 {w}.000000 {h}.000000\n")
        f.write(f"%%PixelDimension: {w} {h}\n")
        f.write("%%Resolution: 72 72\n")
    print("wrote", os.path.basename(xbb), f"({w}x{h})")
