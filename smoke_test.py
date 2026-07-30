"""Smoke test: load Depth Anything V2, run on one image, exercise the whole
degrade -> predict -> metric -> preprocess chain end to end."""
import numpy as np
from PIL import Image
import da2, degrade, metrics, preprocess

# --- make a simple structured test image (gradient sky + textured ground + box)
H, W = 336, 448
img = np.zeros((H, W, 3), np.uint8)
yy = np.linspace(0, 1, H)[:, None]
img[..., 0] = (60 + 120 * yy).astype(np.uint8)          # warm ground/sky ramp
img[..., 1] = (90 + 90 * yy).astype(np.uint8)
img[..., 2] = (150 - 80 * yy).astype(np.uint8)
rng = np.random.default_rng(0)
img[H // 2:] = np.clip(img[H // 2:] + rng.integers(-25, 25, (H // 2, W, 3)), 0, 255)
img[120:230, 150:300] = [200, 180, 160]                 # a near "object"

pi = Image.fromarray(img)
disp_clean = da2.predict_disparity(pi)
print("clean disparity: shape", disp_clean.shape, "range", disp_clean.min(), disp_clean.max())

# degrade (underwater), predict, measure vs clean pseudo-GT
uw = degrade.underwater(img, s=0.7, disp=disp_clean)
disp_uw = da2.predict_disparity(Image.fromarray(uw))
m_uw = metrics.compare(disp_uw, disp_clean)
print("underwater s=0.7 vs clean:", m_uw)

# preprocess (our improvement), predict again, measure
fixed = preprocess.enhance(uw)
disp_fixed = da2.predict_disparity(Image.fromarray(fixed))
m_fixed = metrics.compare(disp_fixed, disp_clean)
print("underwater+preproc  vs clean:", m_fixed)

# save a few visuals
Image.fromarray(img).save("outputs/smoke_clean.png")
Image.fromarray(uw).save("outputs/smoke_underwater.png")
Image.fromarray(fixed).save("outputs/smoke_fixed.png")
Image.fromarray(da2.colorize(disp_clean)).save("outputs/smoke_depth_clean.png")
Image.fromarray(da2.colorize(disp_uw)).save("outputs/smoke_depth_underwater.png")
Image.fromarray(da2.colorize(disp_fixed)).save("outputs/smoke_depth_fixed.png")
print("OK: wrote smoke outputs to outputs/")
