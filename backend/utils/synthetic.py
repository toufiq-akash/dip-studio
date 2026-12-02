"""Synthetic test images (no real biometric data)."""
import cv2
import numpy as np


def synthetic_fingerprint(size: int = 320, seed: int = 0):
    """
    Ridge pattern from a phase field φ(x,y): ridges = cos φ.  Every term  s·atan2(y−y₀, x−x₀)  is a phase vortex,
    which makes ridges end or fork around (x₀, y₀) - i.e. genuine minutiae at known positions.
    Illumination gradient, noise and a blank background are added so that the pipeline has real work to do.
    Returns (uint8 image, list of vortex positions (x, y)).
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    x, y = xx - size / 2, yy - size / 2
    r = np.hypot(x, y * 1.15)
    phase = 2 * np.pi * r / 9.0 + np.arctan2(y, x)
    vortices = [(-55, 35, 1), (48, -45, -1), (25, 75, 1), (-75, -55, -1), (75, 55, 1), (-30, -85, 1)]
    for cx, cy, s in vortices:
        phase += s * np.arctan2(y - cy, x - cx)
    phase += 0.6 * np.sin(x / 37.0) + 0.5 * np.cos(y / 29.0)
    ridge = 0.5 + 0.5 * np.cos(phase)
    finger = cv2.GaussianBlur((((x / (0.43 * size)) ** 2 + (y / (0.47 * size)) ** 2) < 1).astype(np.float32), (0, 0), 3)
    illum = 0.72 + 0.35 * (xx / size) - 0.15 * (yy / size)
    img = (205 - 150 * ridge) * illum
    img = img * finger + 238 * (1 - finger)
    img = img + rng.normal(0, 7, img.shape)
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 0.8)
    return np.clip(img, 0, 255).astype(np.uint8), [(int(size / 2 + cx), int(size / 2 + cy)) for cx, cy, _ in vortices]
