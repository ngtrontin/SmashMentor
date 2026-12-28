"""UT-04: Court Homography Solver.

Pass criteria (ECE411 Logbook):
- Input: 4 pixel corner coordinates of the court and physical court dimensions (13.4m x 6.1m).
- Generates an invertible 3x3 projective matrix H (det(H) != 0).
- Reprojection error <= 1.0 pixel for all 4 corners.
"""

import numpy as np
import pytest

COURT_WIDTH_M = 6.1
COURT_LENGTH_M = 13.4


def compute_homography_dlt(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Compute 3x3 homography matrix H mapping src_pts -> dst_pts using DLT."""
    assert src_pts.shape == (4, 2) and dst_pts.shape == (4, 2)
    A = []
    for (x, y), (u, v) in zip(src_pts, dst_pts):
        A.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        A.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    A = np.asarray(A, dtype=np.float64)
    _, _, vt = np.linalg.svd(A)
    H = vt[-1].reshape(3, 3)
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


def project_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Project 2D points using a 3x3 homography matrix."""
    pts_h = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
    proj = (H @ pts_h.T).T
    assert np.all(np.abs(proj[:, 2]) > 1e-9), "Degenerate projection (z' == 0)"
    return proj[:, :2] / proj[:, 2:3]


def test_ut04_court_homography_invertible_and_accurate():
    # 4 góc sân mẫu theo góc nhìn camera đặt sau sân (pixel)
    court_px = np.array(
        [
            [320.0, 210.0],  # top-left (xa)
            [960.0, 210.0],  # top-right (xa)
            [1180.0, 680.0],  # bottom-right (gần)
            [100.0, 680.0],  # bottom-left (gần)
        ],
        dtype=np.float64,
    )
    # Tọa độ sân chuẩn BWF (mét): width = 6.1m, length = 13.4m
    court_m = np.array(
        [
            [0.0, 0.0],
            [COURT_WIDTH_M, 0.0],
            [COURT_WIDTH_M, COURT_LENGTH_M],
            [0.0, COURT_LENGTH_M],
        ],
        dtype=np.float64,
    )

    H = compute_homography_dlt(court_px, court_m)

    assert H.shape == (3, 3)
    det_h = np.linalg.det(H)
    assert np.isfinite(det_h) and abs(det_h) > 1e-9, f"H is not invertible (det={det_h})"

    H_inv = np.linalg.inv(H)
    reprojected_px = project_points(H_inv, court_m)
    errors = np.linalg.norm(reprojected_px - court_px, axis=1)
    max_error = float(np.max(errors))

    assert max_error <= 1.0, f"Reprojection error too high: {max_error:.4f} px"


def test_ut04_degenerate_collinear_points_rejected():
    collinear_px = np.array(
        [[0.0, 0.0], [100.0, 0.0], [200.0, 0.0], [300.0, 0.0]],
        dtype=np.float64,
    )
    court_m = np.array(
        [[0.0, 0.0], [6.1, 0.0], [6.1, 13.4], [0.0, 13.4]],
        dtype=np.float64,
    )

    H = compute_homography_dlt(collinear_px, court_m)
    assert abs(np.linalg.det(H)) < 1e-6


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
