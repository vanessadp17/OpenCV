import sys

import cv2 as cv
import numpy as np
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
from settings import Settings


def save_calibration(calib: tuple) -> None:
    mtx, dist, rvecs, tvecs = calib
    path = Settings.calib_dir / Settings.calib_data
    np.savez(
        path,
        camMatrix=mtx,
        distCoef=dist,
        rVector=rvecs,
        tVector=tvecs,
    )

def load_calibration():
    path = Settings.calib_dir / f"{Settings.calib_data}.npz"
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"{path} not found. Run 3.1 camera_calibration/calibration_script.py first."
        )
    calib_data = np.load(path)
    print(calib_data.files)

    cam_mat = calib_data["camMatrix"]
    dist_coef = calib_data["distCoef"]
    r_vectors = calib_data["rVector"]
    t_vectors = calib_data["tVector"]
    
    return cam_mat, dist_coef, r_vectors, t_vectors

# ------------------------------------------------------------ checkerboard detection


def board_object_points() -> np.ndarray:
    """3D board corners (z = 0) in mm: (0,0,0), (s,0,0), ... in detection order."""
    cols, rows = Settings.checker_board_dim
    obj = np.zeros((cols * rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    return obj * Settings.checker_square_mm


def _square_px(corners: np.ndarray) -> float:
    """Mean side of one board square in px (distance between neighbouring corners)."""
    cols, rows = Settings.checker_board_dim
    grid = corners.reshape(rows, cols, 2)
    horiz = np.linalg.norm(np.diff(grid, axis=1), axis=2)
    vert = np.linalg.norm(np.diff(grid, axis=0), axis=2)
    return float(np.mean(np.concatenate([horiz.ravel(), vert.ravel()])))


def _canonical_order(corners: np.ndarray) -> np.ndarray:
    """Same corner numbering in every image: corner 0 = the top-left one in the image.

    A 9x7-square board looks the same rotated by 180 deg, so the detector may number
    the corners from either end. Plain calibration doesn't care, but calibrateCameraRO
    models every physical corner and mixes them up. Valid while the board is shot
    roughly upright (not rotated more than ~45 deg in the image plane).
    """
    pts = corners.reshape(-1, 2)
    if (pts[-1] - pts[0]).sum() < 0:          # last corner is up-left of the first one
        return np.ascontiguousarray(corners[::-1])
    return corners


def find_board(gray: np.ndarray, method: str | None = Settings.calib_corner_method) -> np.ndarray | None:
    """Inner checkerboard corners of a full-res gray image, (N, 1, 2) float32, or None.

    Detection first runs on a downscaled copy (fast, also rejects images without a
    board). Then the corners are refined at full resolution:
      "sb"     -> findChessboardCornersSB with CALIB_CB_ACCURACY on the full image
      "subpix" -> cornerSubPix with a window scaled to the square size in px
      None     -> no refinement (rough corners scaled up, good enough for coverage)
    """
    dim = Settings.checker_board_dim
    scale = min(1.0, Settings.calib_detect_max_side / max(gray.shape))
    small = gray if scale == 1.0 else cv.resize(
        gray, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA
    )
    ok, corners = cv.findChessboardCornersSB(small, dim, flags=Settings.chessboard_detect_flags)
    if not ok:
        return None
    # pixel-centre aware mapping from the small image back to full res
    corners = ((corners + 0.5) / scale - 0.5).astype(np.float32)
    corners = _canonical_order(corners)

    if method is None:
        return corners
    if method == "sb":
        if scale == 1.0 and Settings.chessboard_sb_flags == Settings.chessboard_detect_flags:
            return corners
        ok, fine = cv.findChessboardCornersSB(gray, dim, flags=Settings.chessboard_sb_flags)
        return _canonical_order(fine) if ok else None
    if method == "subpix":
        half = int(round(_square_px(corners) * Settings.calib_subpix_win_frac))
        half = int(np.clip(half, Settings.calib_subpix_win_min, Settings.calib_subpix_win_max))
        return cv.cornerSubPix(gray, corners, (half, half), (-1, -1), Settings.termination_criteria)
    raise ValueError(f'unknown corner method "{method}", use "sb" or "subpix"')
