import sys
from pathlib import Path

import cv2
from cv2 import aruco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # src/ on the path
from viewer.sections.settings import Settings as S


def _params(refine: int) -> aruco.DetectorParameters:
    p = aruco.DetectorParameters()
    p.cornerRefinementMethod = refine
    return p


def make_detector() -> aruco.ArucoDetector:
    refine = aruco.CORNER_REFINE_APRILTAG
    return aruco.ArucoDetector(aruco.getPredefinedDictionary(S.aruco_dict), _params(refine))


def _check_corners(
    corners: np.ndarray, img_shape: tuple, margin: int = 10   # px; corners closer to the edge = clipped marker
) -> bool:
    """True if there are 4 finite corners, all inside the image, forming a convex quad."""
    if corners.shape != (4, 2) or not np.all(np.isfinite(corners)):
        return False
    h, w = img_shape[:2]
    x, y = corners[:, 0], corners[:, 1]
    inside = (x >= margin) & (x <= w - 1 - margin) & (y >= margin) & (y <= h - 1 - margin)
    if not np.all(inside):
        # Marker touches the image border: corners are likely clipped/wrong.
        return False
    return bool(cv2.isContourConvex(corners.astype(np.float32).reshape(-1, 1, 2)))


def _check_polygon_area(pts: np.ndarray) -> float:
    """Area of the polygon in px² (shoelace formula)."""
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _check_laplacian_var(gray: np.ndarray, corners: np.ndarray) -> float:
    """Sharpness of the marker region: variance of the Laplacian (higher = sharper)."""
    h, w = gray.shape[:2]
    x = corners[:, 0]
    y = corners[:, 1]
    x0 = max(int(np.floor(x.min())) - 4, 0)
    x1 = min(int(np.ceil(x.max())) + 4, w)
    y0 = max(int(np.floor(y.min())) - 4, 0)
    y1 = min(int(np.ceil(y.max())) + 4, h)
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return 0.0
    lap = cv2.Laplacian(roi, cv2.CV_64F)
    return float(lap.var())


def check_marker(
    gray: np.ndarray,
    corners: np.ndarray,
    min_area: float = 400.0,                         # px², ~20x20 px marker; smaller = too far away
    min_sharpness: float = S.min_sharpness,   # size-normalised; tune for your camera
) -> tuple[bool, str]:
    """Validate one detection. Returns (ok, reason)."""
    pts = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    if not _check_corners(pts, gray.shape):
        return False, "bad corners"
    area = _check_polygon_area(pts)
    if area < min_area:
        return False, f"small ({area:.0f}px2)"
    # Raw Laplacian variance drops as the marker gets bigger (edges are a smaller
    # share of the ROI), so scale by the side length to make it size-independent.
    sharpness = _check_laplacian_var(gray, pts) * np.sqrt(area)
    if sharpness < min_sharpness:
        return False, f"blurry ({sharpness:.0f})"
    return True, "ok"


