"""Demo: force the SYNTHETIC-SKY branch.

The memorial set has no fully-blown flat window, so the synth branch never
fires on it. Here we manufacture one: paint a window-shaped patch flat white
(a hopeless blown window with zero recoverable detail), then let
window_enhance decide. Low confidence -> it fills a believable sky.

Produces a side-by-side before/after in window_output/synth_demo.jpg.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import window_enhance as we  # noqa: E402

OUT = ROOT / "window_output"


def main():
    OUT.mkdir(exist_ok=True)
    base = cv2.imread(str(ROOT / "level2_output" / "level2_window_pull_only.jpg"))
    h, w = base.shape[:2]

    # carve a flat-white "blown window" into a wall area (upper-left)
    x0, y0, x1, y1 = int(w * 0.04), int(h * 0.30), int(w * 0.20), int(h * 0.52)
    blown = base.copy()
    blown[y0:y1, x0:x1] = 255  # pure white = nothing to recover

    fused = blown.astype(np.float32) / 255.0
    mask = np.zeros((h, w), np.uint8)
    mask[y0:y1, x0:x1] = 255

    conf = we.region_confidence(blown, mask)  # flat white -> ~0
    sky = we.synthetic_sky((h, w), mask)
    fm = we.feather(mask, k=31)
    filled = sky * fm + fused * (1 - fm)
    filled_u8 = (filled * 255).clip(0, 255).astype(np.uint8)

    label = blown.copy()
    cv2.putText(label, f"BLOWN (conf {conf:.1f})", (x0, y0 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 1, cv2.LINE_AA)
    cv2.putText(filled_u8, "SYNTHETIC SKY", (x0, y0 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1, cv2.LINE_AA)

    combo = np.hstack([label, filled_u8])
    cv2.imwrite(str(OUT / "synth_demo.jpg"), combo,
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"region confidence (flat white) = {conf:.2f}  -> synth branch")
    print(f"saved {OUT/'synth_demo.jpg'}")


if __name__ == "__main__":
    main()
