# Depth Anything V2 under water: failure analysis & lightweight improvements

Course project (Visual Media, The University of Tokyo). We run **Depth Anything V2**
(Yang et al., *NeurIPS 2024*) on real BlueROV2 footage, quantify where its monocular
depth prediction fails under **turbidity** and **low light**, and add two lightweight,
no-retraining improvements: **underwater dehazing (UDCP) preprocessing** and
**temporal (EMA) smoothing**.

Author: ZENG YAO — Graduate School of Frontier Sciences, Dept. of Human and Engineered
Environmental Studies, Yamashita/An/Hamada Lab.

## Method paper
- Depth Anything V2, NeurIPS 2024 — https://arxiv.org/abs/2406.09414
- Upstream code / models: https://github.com/DepthAnything/Depth-Anything-V2 ·
  `depth-anything/Depth-Anything-V2-Large-hf` (HF). Model weights are downloaded at
  runtime, not redistributed here. (Small = Apache-2.0; Base/Large = CC-BY-NC-4.0.)

## What the code does
| file | role |
|------|------|
| `da2.py` | load Depth Anything V2 (HF) and predict a relative disparity map |
| `degrade.py` | controllable underwater (attenuation+backscatter) and low-light degradations |
| `preprocess.py` | **improvement A** — underwater dehazing (UDCP) + optional WB/CLAHE |
| `metrics.py` | scale/shift-invariant comparison of relative-depth maps (delta1, rmse_n) |
| `temporal_improve.py` | **improvement B** — EMA temporal smoothing + controlled flicker test |
| `extract_frames.py` | pull frames/bursts from the ROV videos (OpenCV, no ffmpeg) |
| `run_failures.py` | one-shot driver: sweeps, qualitative panels, temporal figures, CSV/JSON |
| `ablate_preproc.py` | preprocessing ablation (none / dehaze / wb+clahe) |
| `plot.py` | matplotlib-free (PIL) line & bar charts |

## Evaluation protocol (no depth ground truth needed)
Depth Anything outputs only *relative* depth, so we use a **consistency-under-degradation**
protocol: a clean frame's prediction is the pseudo ground truth `D0`; we degrade the frame
with strength `s`, predict again, and measure the scale/shift-invariant drift from `D0`
(`delta1` ↑ better, `rmse_n` ↓ better). Growing drift = failure.

## Key results
- **Turbidity:** delta1 drops 1.00 → 0.61 as s→0.9. Dehazing overtakes the baseline for
  heavy turbidity (s ≥ ~0.72).
- **Low light:** sharp cliff — delta1 falls from 0.93 (s=0.45) to 0.41 (s=0.6).
- **WB+CLAHE hurts** depth everywhere (negative result).
- **Temporal EMA smoothing** cuts frame-to-frame flicker by ~57–59%.

![underwater](figures/curve_underwater_delta1.png)
![lowlight](figures/curve_lowlight_delta1.png)
![qualitative](figures/qual_mp4_05.png)
![temporal](figures/bar_temporal.png)

## Reproduce
```bash
python -m venv .venv && . .venv/Scripts/activate      # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
# put your frames under data/mkv and data/mp4 (or use extract_frames.py on your videos)
python extract_frames.py --video path/to/video.mp4 --out data/mp4
python run_failures.py          # writes all figures + curves.csv + results_failure.json to outputs/
```

Tested on Windows 11, Python 3.11, RTX 4090, torch 2.6+cu124, transformers 5.14.

## Generative-AI usage
See [`AI_USAGE_LOG.md`](AI_USAGE_LOG.md).
