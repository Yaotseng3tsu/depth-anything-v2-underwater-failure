"""Matplotlib-free plotting (PIL + TTF). Produces clean line and grouped-bar
charts for the report. Used because matplotlib's compiled ft2font DLL is blocked
by this machine's application-control policy; PIL/OpenCV are unaffected."""
from __future__ import annotations
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_PALETTE = [(31, 119, 180), (214, 39, 40), (44, 160, 44), (255, 127, 14),
            (148, 103, 189), (23, 190, 207)]


def _font(size):
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _nice_bounds(vmin, vmax):
    if vmax <= vmin:
        vmax = vmin + 1.0
    pad = 0.06 * (vmax - vmin)
    return vmin - pad, vmax + pad


def line_chart(series, xlabel, ylabel, title, path,
               W=1400, H=950, xlim=None, ylim=None):
    """series: list of {x:[...], y:[...], label:str, color:idx, marker:bool}."""
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_title, f_lab, f_tick, f_leg = _font(38), _font(30), _font(24), _font(26)
    ml, mr, mt, mb = 130, 60, 90, 110
    x0, y0, x1, y1 = ml, H - mb, W - mr, mt
    allx = np.concatenate([np.asarray(s["x"], float) for s in series])
    ally = np.concatenate([np.asarray(s["y"], float) for s in series])
    xmn, xmx = xlim or (allx.min(), allx.max())
    ymn, ymx = ylim or _nice_bounds(ally.min(), ally.max())

    def X(v): return x0 + (v - xmn) / (xmx - xmn) * (x1 - x0)
    def Y(v): return y0 + (v - ymn) / (ymx - ymn) * (y1 - y0)

    # grid + ticks
    for i in range(6):
        gy = ymn + (ymx - ymn) * i / 5
        py = Y(gy)
        d.line([(x0, py), (x1, py)], fill=(230, 230, 230), width=1)
        d.text((x0 - 15, py), f"{gy:.3g}", font=f_tick, fill=(60, 60, 60), anchor="rm")
    for i in range(6):
        gx = xmn + (xmx - xmn) * i / 5
        px = X(gx)
        d.line([(px, y0), (px, y1)], fill=(238, 238, 238), width=1)
        d.text((px, y0 + 12), f"{gx:.2g}", font=f_tick, fill=(60, 60, 60), anchor="mt")
    d.rectangle([x0, y1, x1, y0], outline=(120, 120, 120), width=2)

    for s in series:
        col = _PALETTE[s.get("color", 0) % len(_PALETTE)]
        pts = [(X(a), Y(b)) for a, b in zip(s["x"], s["y"])]
        if len(pts) > 1:
            d.line(pts, fill=col, width=4, joint="curve")
        if s.get("marker", True):
            for (px, py) in pts:
                d.ellipse([px - 6, py - 6, px + 6, py + 6], fill=col,
                          outline=(255, 255, 255), width=2)

    # legend
    lx, ly = x1 - 300, y1 + 20
    for k, s in enumerate(series):
        col = _PALETTE[s.get("color", 0) % len(_PALETTE)]
        yy = ly + k * 38
        d.line([(lx, yy + 12), (lx + 40, yy + 12)], fill=col, width=5)
        d.ellipse([lx + 14, yy + 6, lx + 26, yy + 18], fill=col)
        d.text((lx + 52, yy), s["label"], font=f_leg, fill=(30, 30, 30), anchor="lm")

    d.text((W // 2, 40), title, font=f_title, fill=(0, 0, 0), anchor="mm")
    d.text((W // 2, H - 35), xlabel, font=f_lab, fill=(0, 0, 0), anchor="mm")
    tmp = Image.new("RGB", (int(f_lab.getlength(ylabel)) + 20, 50), "white")
    ImageDraw.Draw(tmp).text((10, 5), ylabel, font=f_lab, fill=(0, 0, 0))
    img.paste(tmp.rotate(90, expand=True), (25, H // 2 - int(f_lab.getlength(ylabel)) // 2))
    img.save(path)
    print("wrote", path)


def grouped_bar(categories, groups, ylabel, title, path, W=1200, H=900, ylim=None):
    """categories: [str]; groups: list of {label, values:[...], color:idx}."""
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_title, f_lab, f_tick, f_leg = _font(36), _font(28), _font(24), _font(26)
    ml, mr, mt, mb = 120, 50, 90, 120
    x0, y0, y1 = ml, H - mb, mt
    x1 = W - mr
    allv = np.concatenate([np.asarray(g["values"], float) for g in groups])
    ymn, ymx = ylim or (0, allv.max() * 1.15)

    def Y(v): return y0 + (v - ymn) / (ymx - ymn) * (y1 - y0)
    for i in range(6):
        gy = ymn + (ymx - ymn) * i / 5
        py = Y(gy)
        d.line([(x0, py), (x1, py)], fill=(230, 230, 230), width=1)
        d.text((x0 - 15, py), f"{gy:.3g}", font=f_tick, fill=(60, 60, 60), anchor="rm")
    d.line([(x0, y0), (x1, y0)], fill=(120, 120, 120), width=2)

    n_cat, n_grp = len(categories), len(groups)
    slot = (x1 - x0) / n_cat
    bw = slot * 0.8 / n_grp
    for ci, cat in enumerate(categories):
        base = x0 + slot * ci + slot * 0.1
        for gi, g in enumerate(groups):
            col = _PALETTE[g.get("color", gi) % len(_PALETTE)]
            v = g["values"][ci]
            bx0 = base + gi * bw
            d.rectangle([bx0, Y(v), bx0 + bw * 0.92, y0], fill=col)
            d.text((bx0 + bw * 0.46, Y(v) - 8), f"{v:.3g}", font=f_tick,
                   fill=(30, 30, 30), anchor="mb")
        d.text((x0 + slot * ci + slot / 2, y0 + 12), cat, font=f_lab,
               fill=(0, 0, 0), anchor="mt")

    lx, ly = x1 - 300, y1 + 10
    for k, g in enumerate(groups):
        col = _PALETTE[g.get("color", k) % len(_PALETTE)]
        yy = ly + k * 36
        d.rectangle([lx, yy, lx + 28, yy + 24], fill=col)
        d.text((lx + 40, yy + 12), g["label"], font=f_leg, fill=(30, 30, 30), anchor="lm")

    d.text((W // 2, 40), title, font=f_title, fill=(0, 0, 0), anchor="mm")
    tmp = Image.new("RGB", (int(f_lab.getlength(ylabel)) + 20, 50), "white")
    ImageDraw.Draw(tmp).text((10, 5), ylabel, font=f_lab, fill=(0, 0, 0))
    img.paste(tmp.rotate(90, expand=True), (25, H // 2 - int(f_lab.getlength(ylabel)) // 2))
    img.save(path)
    print("wrote", path)
