"""Generalized AutoHDR pipeline for arbitrary bracket sets.

Takes any number (>=2) of bracketed exposures in any order:
sorts by brightness, aligns, fuses (Mertens), pulls highlights
from the darkest bracket, then applies the finishing pass.
"""
import cv2
import numpy as np

import level2_enhance as l2


def process_brackets(images):
    if len(images) < 2:
        raise ValueError("need at least 2 bracketed exposures")

    # darkest first — upload order is unknown
    images = sorted(images, key=lambda im: im.mean())

    # alignment needs equal sizes; resize to the smallest frame
    h = min(im.shape[0] for im in images)
    w = min(im.shape[1] for im in images)
    images = [
        im if im.shape[:2] == (h, w)
        else cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        for im in images
    ]

    cv2.createAlignMTB().process(images, images)
    fused = cv2.createMergeMertens().process(images)

    # window pull: where the mid exposure clips, feather in the darkest
    mid = images[len(images) // 2]
    mid_gray = cv2.cvtColor(mid, cv2.COLOR_BGR2GRAY)
    mask = np.clip((mid_gray.astype(np.float32) - 220.0) / 30.0, 0, 1)
    mask = cv2.GaussianBlur(mask, (31, 31), 0)[..., None]
    dark = np.clip(images[0].astype(np.float32) / 255.0 * 1.6, 0, 1)
    img = fused * (1 - mask) + dark * mask

    img = l2.gray_world_wb(img.astype(np.float32))
    img = l2.lift_shadows(img)
    img = l2.s_curve(img)
    img = l2.boost_saturation(img)
    img = l2.sharpen(img)
    return (img * 255).clip(0, 255).astype("uint8")
