"""Build a contact sheet of extracted frames and run depth on a couple of them
so we can eyeball the data and the model's behaviour on real underwater frames."""
import os, glob, cv2, numpy as np
from PIL import Image
import da2


def contact_sheet(folder, out, cols=4, w=480):
    files = sorted(glob.glob(os.path.join(folder, "even_*.png")))
    tiles = []
    for f in files:
        im = cv2.imread(f)
        h = int(im.shape[0] * w / im.shape[1])
        im = cv2.resize(im, (w, h))
        cv2.putText(im, os.path.basename(f), (8, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)
        tiles.append(im)
    if not tiles:
        print("no frames in", folder); return
    hh = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, hh - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    rows = []
    for i in range(0, len(tiles), cols):
        row = tiles[i:i + cols]
        while len(row) < cols:
            row.append(np.zeros_like(tiles[0]))
        rows.append(np.hstack(row))
    cv2.imwrite(out, np.vstack(rows))
    print("wrote", out)


def depth_pair(frame_path, out):
    bgr = cv2.imread(frame_path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    disp = da2.predict_disparity(Image.fromarray(rgb))
    dcol = da2.colorize(disp)
    dcol_bgr = cv2.cvtColor(dcol, cv2.COLOR_RGB2BGR)
    dcol_bgr = cv2.resize(dcol_bgr, (bgr.shape[1], bgr.shape[0]))
    cv2.imwrite(out, np.hstack([bgr, dcol_bgr]))
    print("wrote", out)


if __name__ == "__main__":
    contact_sheet("data/mp4", "outputs/sheet_mp4.png")
    contact_sheet("data/mkv", "outputs/sheet_mkv.png")
    for tag in ["mp4", "mkv"]:
        for k in ["02", "05"]:
            fs = glob.glob(f"data/{tag}/even_{k}_*.png")
            if fs:
                depth_pair(fs[0], f"outputs/depth_{tag}_{k}.png")
