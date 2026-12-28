"""UT-08: Court Coordinate Projection.

Pass criteria (ECE411 Logbook):
- Take player foot coordinates (foot_x, foot_y) from YOLOv8-Pose and multiply by 3x3 H
  to map onto BWF court meters (x_m, y_m) in (0-6.1m x 0-13.4m).
- Projection matrix is valid (z' != 0).
- Interpolated 4-corner points align with court boundaries.
- Valid court coordinate projection rate is high.
"""

import numpy as np
import pytest

COURT_WIDTH_M = 6.1
COURT_LENGTH_M = 13.4


def build_homography(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    A = []
    for (x, y), (u, v) in zip(src_pts, dst_pts):
        A.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        A.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(A, dtype=np.float64))
    H = vt[-1].reshape(3, 3)
    return H / H[2, 2]


def project_foot_to_court(H: np.ndarray, foot_xy: np.ndarray) -> tuple:
    vec = H @ np.array([foot_xy[0], foot_xy[1], 1.0], dtype=np.float64)
    z_prime = float(vec[2])
    if abs(z_prime) < 1e-9:
        raise ValueError("Invalid projection: z' == 0")
    x_m = float(vec[0] / z_prime)
    y_m = float(vec[1] / z_prime)
    return x_m, y_m, z_prime


def is_inside_bwf_court(x_m: float, y_m: float, margin: float = 0.05) -> bool:
    return (
        -margin <= x_m <= COURT_WIDTH_M + margin
        and -margin <= y_m <= COURT_LENGTH_M + margin
    )


def test_ut08_projection_corners_and_player_feet():
    court_px = np.array(
        [[320.0, 210.0], [960.0, 210.0], [1180.0, 680.0], [100.0, 680.0]],
        dtype=np.float64,
    )
    court_m = np.array(
        [[0.0, 0.0], [COURT_WIDTH_M, 0.0], [COURT_WIDTH_M, COURT_LENGTH_M], [0.0, COURT_LENGTH_M]],
        dtype=np.float64,
    )
    H = build_homography(court_px, court_m)

    # 1. Verify 4 corners align with BWF court boundaries
    for px, expected_m in zip(court_px, court_m):
        x_m, y_m, z_prime = project_foot_to_court(H, px)
        assert abs(z_prime) > 1e-6
        assert np.hypot(x_m - expected_m[0], y_m - expected_m[1]) < 1e-3

    # 2. Verify high valid projection rate for sampled in-court foot positions
    H_inv = np.linalg.inv(H)
    grid_x = np.linspace(0.5, COURT_WIDTH_M - 0.5, 5)
    grid_y = np.linspace(1.0, COURT_LENGTH_M - 1.0, 5)

    valid_count = 0
    total_count = 0
    for gx in grid_x:
        for gy in grid_y:
            total_count += 1
            px_x, px_y, _ = project_foot_to_court(H_inv, np.array([gx, gy]))
            proj_x, proj_y, z_prime = project_foot_to_court(H, np.array([px_x, px_y]))
            if abs(z_prime) > 1e-6 and is_inside_bwf_court(proj_x, proj_y):
                valid_count += 1

    valid_rate = valid_count / total_count
    assert valid_rate == 1.0, f"Valid court projection rate too low: {valid_rate:.2%}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
