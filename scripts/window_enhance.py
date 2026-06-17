"""Window-aware enhancement with two branches.

For every detected window region we measure how much real detail is
recoverable from the darkest bracket, then choose a branch:

  HIGH confidence (view is there)  -> REAL PULL + natural color enhance
                                      (sky/foliage/water selectively lifted)
  LOW  confidence (fully blown)    -> SYNTHETIC SKY (light, controlled
                                      "hallucination": a procedural sky
                                      gradient + soft clouds, no inventing
                                      of fake scenery)

Window detection here is luminosity + connected-components (training-free,
no downloads). `detect_window_regions` is intentionally isolated so it can
later be swapped for a SegFormer/ADE20K semantic mask without touching the
rest of the pipeline.

Run:  python3 scripts/window_enhance.py
Outputs land in window_output/ (final + a debug overlay).
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import level2_enhance as l2  # noqa: E402

INPUT = ROOT / "input_brackets"
OUTPUT = ROOT / "window_output"

BRACKETS = ["memorial00.png", "memorial03.png", "memorial06.png",
            "memorial09.png", "memorial12.png"]
DARK_IDX, MID_IDX = 0, 2

# confidence threshold: detail (std of laplacian) in the recovered region.
# above -> real view exists; below -> treat as fully blown.
CONFIDENCE_T = 6.0
MIN_REGION_FRAC = 0.0008  # ignore specular dots; keep real windows


def load_brackets():
    imgs = []
    for n in BRACKETS:
        im = cv2.imread(str(INPUT / n))
        if im is None:
            sys.exit(f"missing input: {n}")
        imgs.append(im)
    cv2.createAlignMTB().process(imgs, imgs)
    return imgs


def fuse(images):
    return cv2.createMergeMertens().process(images)  # float32 ~0-1


def detect_window_regions(mid_bgr):
    """Bright blobs that are window candidates.

    Swap this body for a SegFormer 'windowpane' mask in production; the
    return contract (list of uint8 0/255 masks) stays identical.
    """
    gray = cv2.cvtColor(mid_bgr, cv2.COLOR_BGR2GRAY)
    bright = (gray > 215).astype(np.uint8) * 255
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE,
                              np.ones((9, 9), np.uint8))
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN,
                              np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    h, w = gray.shape
    min_area = MIN_REGION_FRAC * h * w
    regions = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            regions.append((labels == i).astype(np.uint8) * 255)
    return regions


def region_confidence(dark_bgr, region_mask):
    """How much real detail sits behind the blown area, seen in the
    darkest bracket. Flat/white region -> low; textured view -> high."""
    ys, xs = np.where(region_mask > 0)
    if len(ys) == 0:
        return 0.0
    crop = dark_bgr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).std())


def feather(mask, k=21):
    m = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (k, k), 0)
    return m[..., None]


def natural_color_enhance(region_bgr):
    """Lift the outdoor view to natural color: sky bluer, foliage greener,
    water cleaner — selectively, by hue, only where it already is."""
    hsv = cv2.cvtColor((region_bgr * 255).astype(np.uint8),
                       cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    sky = ((h > 90) & (h < 130)).astype(np.float32)      # blue
    green = ((h > 35) & (h < 85)).astype(np.float32)     # foliage
    s += sky * 35 + green * 30                           # vibrance per class
    v += sky * 8                                         # sky a touch brighter
    hsv[..., 1] = np.clip(s, 0, 255)
    hsv[..., 2] = np.clip(v, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    out = out.astype(np.float32) / 255.0
    # gentle clarity so the recovered view reads crisp
    blur = cv2.GaussianBlur(out, (0, 0), 1.2)
    return np.clip(out + 0.35 * (out - blur), 0, 1)


def synthetic_sky(shape, region_mask):
    """A believable sky for a fully blown window: vertical blue gradient
    + low-frequency cloud hints. Deterministic, no scenery invented."""
    h, w = shape
    ys, xs = np.where(region_mask > 0)
    y0, y1 = ys.min(), ys.max()
    top = np.array([235, 206, 135], np.float32) / 255.0   # BGR light horizon
    bot = np.array([225, 150, 70], np.float32) / 255.0    # deeper sky blue
    sky = np.zeros((h, w, 3), np.float32)
    for y in range(y0, y1 + 1):
        t = (y - y0) / max(y1 - y0, 1)
        sky[y] = bot * t + top * (1 - t)
    # soft clouds from blurred coarse noise (seeded for reproducibility)
    rng = np.random.default_rng(7)
    noise = rng.random((max(h // 32, 1), max(w // 32, 1))).astype(np.float32)
    noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    noise = cv2.GaussianBlur(noise, (0, 0), 8)
    clouds = np.clip((noise - 0.55) * 2.2, 0, 1)[..., None]
    return np.clip(sky + clouds * 0.35, 0, 1)


def main():
    OUTPUT.mkdir(exist_ok=True)
    images = load_brackets()
    fused = fuse(images)
    dark = images[DARK_IDX]
    mid = images[MID_IDX]

    result = fused.copy()
    debug = (fused * 255).astype(np.uint8).copy()
    dark_f = np.clip(dark.astype(np.float32) / 255.0 * 1.6, 0, 1)

    regions = detect_window_regions(mid)
    n_real, n_synth = 0, 0
    for mask in regions:
        conf = region_confidence(dark, mask)
        fm = feather(mask)
        if conf >= CONFIDENCE_T:                 # real view present
            pulled = dark_f * fm + fused * (1 - fm)
            enhanced = natural_color_enhance(pulled)
            result = enhanced * fm + result * (1 - fm)
            color, label = (0, 200, 0), f"REAL {conf:.0f}"
            n_real += 1
        else:                                    # fully blown -> light synth
            sky = synthetic_sky(fused.shape[:2], mask)
            result = sky * fm + result * (1 - fm)
            color, label = (0, 140, 255), f"SYNTH {conf:.0f}"
            n_synth += 1
        ys, xs = np.where(mask > 0)
        cv2.rectangle(debug, (xs.min(), ys.min()), (xs.max(), ys.max()),
                      color, 2)
        cv2.putText(debug, label, (xs.min(), max(ys.min() - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    # finishing pass over the whole frame (same as Level 2)
    img = l2.gray_world_wb(result.astype(np.float32))
    img = l2.lift_shadows(img)
    img = l2.s_curve(img)
    img = l2.boost_saturation(img)
    img = l2.sharpen(img)

    cv2.imwrite(str(OUTPUT / "window_final.jpg"),
                (img * 255).clip(0, 255).astype("uint8"),
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(OUTPUT / "window_debug.jpg"), debug,
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"regions: {n_real} real-pull, {n_synth} synthetic-sky")
    print(f"saved {OUTPUT/'window_final.jpg'} and window_debug.jpg")


if __name__ == "__main__":
    main()
