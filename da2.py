"""Depth Anything V2 wrapper (HuggingFace transformers).

Loads the model once and predicts a relative *disparity* map (higher = closer,
which is what Depth Anything natively outputs). All downstream analysis treats
this as a relative depth cue and aligns it with a per-image affine transform.
"""
from __future__ import annotations
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

# Model choices (HF hub ids):
#   depth-anything/Depth-Anything-V2-Small-hf   (Apache-2.0, ~25M params)
#   depth-anything/Depth-Anything-V2-Base-hf    (CC-BY-NC-4.0)
#   depth-anything/Depth-Anything-V2-Large-hf   (CC-BY-NC-4.0, best quality)
_DEFAULT = "depth-anything/Depth-Anything-V2-Large-hf"

_processor = None
_model = None
_device = None


def load(model_id: str = _DEFAULT):
    global _processor, _model, _device
    if _model is not None:
        return
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    _processor = AutoImageProcessor.from_pretrained(model_id)
    _model = AutoModelForDepthEstimation.from_pretrained(model_id).to(_device).eval()
    print(f"[da2] loaded {model_id} on {_device}")


@torch.no_grad()
def predict_disparity(img: Image.Image, model_id: str = _DEFAULT) -> np.ndarray:
    """Return the raw predicted disparity at the original image resolution.

    Higher values = nearer. This is a *relative* cue (no metric scale).
    """
    load(model_id)
    img = img.convert("RGB")
    inputs = _processor(images=img, return_tensors="pt").to(_device)
    out = _model(**inputs)
    pred = out.predicted_depth  # (1, H', W') disparity-like
    pred = torch.nn.functional.interpolate(
        pred.unsqueeze(1), size=img.size[::-1], mode="bicubic", align_corners=False
    ).squeeze()
    return pred.detach().float().cpu().numpy()


def colorize(disp: np.ndarray) -> np.ndarray:
    """Map a disparity map to an 8-bit RGB visualization (OpenCV INFERNO)."""
    import cv2
    d = disp.astype(np.float32)
    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    d = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    d8 = (d * 255).astype(np.uint8)
    bgr = cv2.applyColorMap(d8, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
