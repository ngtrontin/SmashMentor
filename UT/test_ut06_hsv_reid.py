"""UT-06: HSV Re-ID Matcher.

Pass criteria (ECE411 Logbook):
- Extract upper-body torso crops of the same player across two frames and compute HSV histograms.
- Cosine similarity >= 0.85 for the same player.
- Cosine similarity <= 0.50 for different jerseys.

Note from Logbook:
- On real court video with lighting shifts/blur, pure HSV Re-ID may drop below 0.85.
- Recommended improvement in logbook: combine with ByteTrack ID locking (see UT-09).
"""

import cv2
import numpy as np
import pytest


def compute_hsv_histogram(crop_bgr: np.ndarray, h_bins: int = 18, s_bins: int = 16) -> np.ndarray:
    """Compute normalized 2D HSV (Hue, Saturation) histogram for a torso crop.

    Applies mild circular smoothing along the Hue axis so red jerseys near the
    H=0 / H=179 wrap-around boundary remain consistent across frames.
    """
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [h_bins, s_bins], [0, 180, 0, 256])
    # Smooth circularly along Hue (axis=0) to handle H=0/179 wrap-around for red jerseys
    wrapped = np.vstack([hist[-1:], hist, hist[:1]])
    smoothed = cv2.GaussianBlur(wrapped, (3, 3), sigmaX=0.8, sigmaY=1.0)
    return smoothed[1:-1].flatten().astype(np.float64)


def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(v1, v2) / denom)


def make_torso_crop(bgr_color: tuple, noise_std: float = 4.0, seed: int = 0) -> np.ndarray:
    """Create a synthetic upper-body torso crop (H=80, W=60) with mild texture noise."""
    rng = np.random.default_rng(seed)
    base = np.full((80, 60, 3), bgr_color, dtype=np.float32)
    noise = rng.normal(0.0, noise_std, base.shape).astype(np.float32)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def test_ut06_same_player_high_similarity():
    # Người chơi mặc áo đỏ trong 2 frame liên tiếp
    crop_f1 = make_torso_crop((30, 30, 220), noise_std=4.0, seed=1)
    crop_f2 = make_torso_crop((35, 28, 215), noise_std=4.0, seed=2)

    h1 = compute_hsv_histogram(crop_f1)
    h2 = compute_hsv_histogram(crop_f2)
    sim = cosine_similarity(h1, h2)

    assert sim >= 0.85, f"Same-player cosine similarity too low: {sim:.3f}"


def test_ut06_different_jerseys_low_similarity():
    # Áo đỏ vs áo xanh dương
    crop_red = make_torso_crop((30, 30, 220), noise_std=4.0, seed=10)
    crop_blue = make_torso_crop((220, 60, 30), noise_std=4.0, seed=20)

    h_red = compute_hsv_histogram(crop_red)
    h_blue = compute_hsv_histogram(crop_blue)
    sim = cosine_similarity(h_red, h_blue)

    assert sim <= 0.50, f"Different-jersey cosine similarity too high: {sim:.3f}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
