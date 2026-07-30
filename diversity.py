"""A: external-video-specific failure figure (thin tether / surface reflection /
backscatter glow) with annotations.
B: depth gallery across both videos to show variety."""
import glob, cv2, numpy as np
from PIL import Image
import da2

OUT = "outputs"

def load_rgb(p): return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)

def depth_bgr(rgb, W, H):
    d = da2.colorize(da2.predict_disparity(Image.fromarray(rgb)))
    return cv2.cvtColor(cv2.resize(d, (W, H)), cv2.COLOR_RGB2BGR)

def arrow(img, tip, txt, txtpos, color=(0, 255, 255)):
    h, w = img.shape[:2]
    tp = (int(tip[0]*w), int(tip[1]*h))
    tx = (int(txtpos[0]*w), int(txtpos[1]*h))
    cv2.arrowedLine(img, tx, tp, color, 3, tipLength=0.15)
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.rectangle(img, (tx[0]-4, tx[1]-th-6), (tx[0]+tw+4, tx[1]+6), (0,0,0), -1)
    cv2.putText(img, txt, tx, cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

# ---------- A: annotated external-video failures ----------
def failure_external(frame_path, tag, annots):
    rgb = load_rgb(frame_path)
    H, W = rgb.shape[:2]
    left = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    right = depth_bgr(rgb, W, H)
    for tip, txt, txtpos in annots:
        arrow(right, tip, txt, txtpos)
    cv2.putText(left, "original", (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0,255,255), 3)
    cv2.putText(right, "predicted depth", (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0,255,255), 3)
    cv2.imwrite(f"{OUT}/failext_{tag}.png", np.hstack([left, right]))
    print("wrote failext_"+tag)

# ---------- B: depth gallery ----------
def gallery(specs, out, tile_w=420):
    cols = []
    for path, label in specs:
        rgb = load_rgb(path)
        h = int(rgb.shape[0]*tile_w/rgb.shape[1])
        top = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (tile_w, h))
        bot = depth_bgr(rgb, tile_w, h)
        col = np.vstack([top, bot])
        cv2.putText(col, label, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cols.append(col)
    hh = max(c.shape[0] for c in cols)
    cols = [cv2.copyMakeBorder(c, 0, hh-c.shape[0], 0, 0, cv2.BORDER_CONSTANT) for c in cols]
    cv2.imwrite(out, np.hstack(cols)); print("wrote", out)

if __name__ == "__main__":
    # A: two external frames; annotations are (tip_xy, text, text_xy) in [0,1]
    ext = sorted(glob.glob("data/mkv/even_*.png"))
    failure_external(ext[2], "mkv_02", [
        ((0.12, 0.82), "thin tether -> false 'near'", (0.02, 0.96)),
        ((0.50, 0.12), "surface reflection ignored", (0.30, 0.06)),
        ((0.82, 0.42), "backscatter glow misread", (0.55, 0.95)),
    ])
    failure_external(ext[6], "mkv_06", [
        ((0.14, 0.80), "thin tether -> false 'near'", (0.02, 0.96)),
        ((0.50, 0.12), "surface reflection ignored", (0.30, 0.06)),
    ])
    # B: gallery over both videos
    mp4 = sorted(glob.glob("data/mp4/even_*.png"))
    mkv = sorted(glob.glob("data/mkv/even_*.png"))
    specs = [(mp4[1], "onboard 1"), (mp4[3], "onboard 2"), (mp4[5], "onboard 3"), (mp4[7], "onboard 4"),
             (mkv[0], "external 1"), (mkv[2], "external 2"), (mkv[4], "external 3"), (mkv[6], "external 4")]
    gallery(specs, f"{OUT}/gallery_depth.png")
