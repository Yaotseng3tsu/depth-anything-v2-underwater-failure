"""Extract frames from the ROV videos with OpenCV (no ffmpeg needed).

- N evenly spaced frames  -> qualitative variety
- a short consecutive burst -> temporal-consistency study (Step 4)
"""
from __future__ import annotations
import os, cv2, argparse


def extract(video, out_dir, n_even=8, burst_len=30, burst_at=0.5):
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # evenly spaced
    idxs = [int(total * (i + 0.5) / n_even) for i in range(n_even)]
    saved = []
    for k, fi in enumerate(idxs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if ok:
            p = os.path.join(out_dir, f"even_{k:02d}_f{fi}.png")
            cv2.imwrite(p, frame)
            saved.append(p)
    # consecutive burst for temporal consistency
    burst_dir = os.path.join(out_dir, "burst")
    os.makedirs(burst_dir, exist_ok=True)
    start = int(total * burst_at)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for j in range(burst_len):
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imwrite(os.path.join(burst_dir, f"b_{j:03d}.png"), frame)
    cap.release()
    print(f"{video}: {len(saved)} even frames + burst({burst_len}) -> {out_dir}")
    return saved


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--burst", type=int, default=30)
    a = ap.parse_args()
    extract(a.video, a.out, a.n, a.burst)
