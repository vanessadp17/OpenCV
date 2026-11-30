import sys
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # src/ on the path
from viewer.sections.marker_detection import make_detector, check_marker
from viewer.sections.settings import Settings as S


def redistort(pts: np.ndarray, cam_mat: np.ndarray, dist_coef: np.ndarray) -> np.ndarray:
    """Inverse of _undistort: undistorted pixels -> raw (distorted) image pixels."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    norm = (pts - cam_mat[:2, 2]) / np.diag(cam_mat)[:2]
    obj = np.hstack([norm, np.ones((len(norm), 1))])
    img, _ = cv.projectPoints(obj, np.zeros(3), np.zeros(3), cam_mat, dist_coef)
    return img.reshape(-1, 2)


def draw_scale(frame: np.ndarray) -> tuple[float, int]:
    """Font scale / line thickness that stay readable on large photos."""
    scale = max(frame.shape[1] / 1000, 1.0)   # 1000 px wide = scale 1
    return scale, max(int(scale), 1)


def undistort(pts: np.ndarray, cam_mat: np.ndarray, dist_coef: np.ndarray) -> np.ndarray:
    """Remove lens distortion from pixel points, keeping them in pixel units."""
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
    return cv.undistortPoints(pts, cam_mat, dist_coef, P=cam_mat).reshape(-1, 2)


def lens_ok(pts: np.ndarray, cam_mat: np.ndarray, dist_coef: np.ndarray,
            hull: np.ndarray | None) -> np.ndarray:
    """Per raw pixel point: can the lens model be trusted there? (bool array)

    True when the point lies inside the calibrated region `hull` (corners the calibration
    saw; None = unknown, not checked) AND undistorting then re-distorting it lands within
    1 px of where it started (the model is extrapolated and unstable where it doesn't).
    """
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    ok = np.linalg.norm(redistort(undistort(pts, cam_mat, dist_coef), cam_mat, dist_coef)
                        - pts, axis=1) <= 1.0          # px; round-trip tolerance
    if hull is not None:
        h32 = np.asarray(hull, np.float32).reshape(-1, 1, 2)
        ok &= np.array([cv.pointPolygonTest(h32, (float(x), float(y)), False) >= 0
                        for x, y in pts])
    return ok


def marker_homography(
    gray: np.ndarray, cam_mat: np.ndarray, dist_coef: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Calibrate on the first valid ArUco marker.

    Returns (H, corners): H maps undistorted pixels to mm on the marker plane,
    corners are the marker's raw pixel corners (for drawing). None if no valid marker.
    """
    marker_corners, marker_ids, _ = make_detector().detectMarkers(gray)
    if marker_ids is None:
        return None

    L = S.marker_length_mm
    # ArUco corner order: top-left, top-right, bottom-right, bottom-left
    plane_mm = np.array([[0, 0], [L, 0], [L, L], [0, L]], dtype=np.float32)

    for corners in marker_corners:
        pts = corners.reshape(4, 2)
        ok, _ = check_marker(gray, pts)
        if ok:
            H = cv.getPerspectiveTransform(undistort(pts, cam_mat, dist_coef), plane_mm)
            return H, pts
    return None

def plane_mm(pts: np.ndarray, cam_mat: np.ndarray, dist_coef: np.ndarray,
             H: np.ndarray) -> np.ndarray:
    """Raw image pixels (N, 2) -> mm on the marker plane: undistort, then the marker homography.

    The one px -> mm mapping used by every gap measurement (manual pairs and model sections).
    """
    und = undistort(pts, cam_mat, dist_coef).reshape(-1, 1, 2).astype(np.float64)
    return cv.perspectiveTransform(und, H).reshape(-1, 2)
