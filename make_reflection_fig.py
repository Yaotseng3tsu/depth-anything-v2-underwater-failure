"""Report figure: calm-surface specular reflection is reconstructed as a phantom
near-field object. Two external frames, original | depth, with annotations."""
import glob, cv2, numpy as np
from PIL import Image
import da2

def load_rgb(p): return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)

def arrow(img, tip, txt, txtpos, color=(0, 255, 255)):
    h, w = img.shape[:2]
    tp = (int(tip[0]*w), int(tip[1]*h)); tx = (int(txtpos[0]*w), int(txtpos[1]*h))
    cv2.arrowedLine(img, tx, tp, color, 3, tipLength=0.12)
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(img, (tx[0]-4, tx[1]-th-6), (tx[0]+tw+4, tx[1]+6), (0,0,0), -1)
    cv2.putText(img, txt, tx, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

rows = []
annot = {
    "00": [((0.30, 0.05), "mirror image -> phantom 'near'", (0.02, 0.20)),
           ((0.28, 0.55), "real ROV (near, correct)", (0.40, 0.80))],
    "01": [((0.30, 0.05), "mirror image -> phantom 'near'", (0.02, 0.20)),
           ((0.28, 0.55), "real ROV (near, correct)", (0.40, 0.80))],
}
for k in ["00", "01"]:
    rgb = load_rgb(glob.glob(f"data/mkv/even_{k}_*.png")[0]); H, W = rgb.shape[:2]
    disp = da2.predict_disparity(Image.fromarray(rgb))
    dcol = cv2.cvtColor(cv2.resize(da2.colorize(disp), (W, H)), cv2.COLOR_RGB2BGR)
    left = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.putText(left, "original (calm surface)", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2)
    cv2.putText(dcol, "predicted depth", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2)
    for tip, txt, tp in annot[k]:
        arrow(dcol, tip, txt, tp)
    rows.append(np.hstack([left, dcol]))
cv2.imwrite("outputs/fig_reflection.png", np.vstack(rows))
print("wrote outputs/fig_reflection.png")
