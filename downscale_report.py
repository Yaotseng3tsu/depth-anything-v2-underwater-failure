"""Downscale report figures to max width 1800px (print-quality, small PDF)."""
import glob, os
from PIL import Image
R = r"C:\Users\uw129\OneDrive\Desktop\Visual Media\report\figures"
for p in glob.glob(os.path.join(R, "*.png")):
    im = Image.open(p)
    if im.width > 1800:
        h = round(im.height * 1800 / im.width)
        im.resize((1800, h), Image.LANCZOS).save(p, optimize=True)
        print("resized", os.path.basename(p), 1800, h)
    else:
        print("kept", os.path.basename(p), im.width)
