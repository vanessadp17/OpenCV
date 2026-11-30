import sys

import cv2 as cv
import numpy as np
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]   # src/
sys.path.insert(0, str(REPO_ROOT))
from viewer.sections.exif import read_exif
from viewer.sections.settings import Settings as S

# find_board(): flags for the fast detection on the downscaled copy, and for the full-res
# findChessboardCornersSB refinement (calib_corner_method "sb")
DETECT_FLAGS = cv.CALIB_CB_NORMALIZE_IMAGE | cv.CALIB_CB_EXHAUSTIVE
SB_FLAGS = cv.CALIB_CB_NORMALIZE_IMAGE | cv.CALIB_CB_EXHAUSTIVE | cv.CALIB_CB_ACCURACY

# Edge coverage (vet_iphone_images.py + calibration_script.py): the lens model is only
# measured where chessboard corners were; at the image border it is extrapolated and can
# be badly wrong. Each image edge is split into EDGE_SEGMENTS pieces; a piece is covered
# when EDGE_MIN_PHOTOS photos put a corner within EDGE_BAND of that edge.
EDGE_SEGMENTS = 5          # segments per image edge
EDGE_BAND = 0.06           # band depth, fraction of the image side (a whole 8x6 board's
                           # outer corners get ~1 square from the frame edge: ~150-250 px at 1 m)
EDGE_MIN_PHOTOS = 1        # photos with a corner in a segment for it to count as covered
EDGES = ("top", "bottom", "left", "right")


# ------------------------------------------------------------ orientation
# A phone stores every photo in the sensor frame (iPhone: 5712x4284) and only sets the
# EXIF Orientation tag; cv.imread turns the pixels upright. The lens doesn't change when
# the phone is turned, so one calibration in the sensor frame is valid for every
# orientation: K and D are rotated exactly into the upright frame of each photo.


def _sensor_to_upright(orientation: int, sensor_size) -> np.ndarray:
    """3x3 affine: sensor pixel (x, y, 1) -> upright (cv.imread) pixel, per EXIF Orientation."""
    w1, h1 = sensor_size[0] - 1, sensor_size[1] - 1
    A = {
        1: [[1, 0, 0], [0, 1, 0]],
        3: [[-1, 0, w1], [0, -1, h1]],    # rotated 180 deg
        6: [[0, -1, h1], [1, 0, 0]],      # rotate 90 deg clockwise to display (portrait)
        8: [[0, 1, 0], [-1, 0, w1]],      # rotate 90 deg counter-clockwise to display
    }.get(orientation)
    if A is None:
        raise ValueError(f"EXIF orientation {orientation} (mirrored image?) is not supported")
    return np.array(A + [[0, 0, 1]], dtype=np.float64)


def upright_size(orientation: int, sensor_size) -> tuple[int, int]:
    """(width, height) of the upright image."""
    w, h = sensor_size
    return (h, w) if orientation in (6, 8) else (w, h)


def to_sensor(pts: np.ndarray, orientation: int, sensor_size) -> np.ndarray:
    """Upright-image pixels -> sensor-frame pixels, same shape and dtype as pts."""
    A = np.linalg.inv(_sensor_to_upright(orientation, sensor_size))
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    out = p @ A[:2, :2].T + A[:2, 2]
    return out.reshape(np.shape(pts)).astype(np.asarray(pts).dtype)


def from_sensor(pts: np.ndarray, orientation: int, sensor_size) -> np.ndarray:
    """Sensor-frame pixels -> upright-image pixels."""
    A = _sensor_to_upright(orientation, sensor_size)
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    out = p @ A[:2, :2].T + A[:2, 2]
    return out.reshape(np.shape(pts)).astype(np.asarray(pts).dtype)


def orient_calibration(K: np.ndarray, D: np.ndarray, orientation: int, sensor_size):
    """K, D of the sensor frame -> K, D of the upright image (exact, no re-calibration).

    The pixel map is u = A [x y 1]; its 2x2 part R also rotates the normalised image
    coordinates (n' = R n), so K' = A K R^T. Radial terms are rotation invariant; the
    tangential vector t = (p2, p1) rotates with the image: t' = R t.
    """
    D = np.asarray(D, np.float64).ravel()
    if np.any(D[5:]):
        raise ValueError("only the default 5-coefficient distortion model can be rotated")
    A = _sensor_to_upright(orientation, sensor_size)
    R = np.eye(3)
    R[:2, :2] = A[:2, :2]
    K2 = A @ np.asarray(K, np.float64) @ R.T
    D2 = D.copy()
    if len(D2) >= 4:
        p2, p1 = R[:2, :2] @ np.array([D[3], D[2]])
        D2[2], D2[3] = p1, p2
    return K2, D2.reshape(1, -1)


def image_orientation(path: str | Path | None, size) -> tuple[int, bool]:
    """(EXIF orientation, read_from_exif) of an upright image of `size` (width, height).

    Without EXIF (PNG, exported / edited photo) it is guessed from the shape relative to
    the sensor: rotated shape -> 6, sensor shape -> 1. That can't see a 180 deg turn (3 / 8).
    """
    if path is not None:
        o = read_exif(path).get("Orientation")
        if o in (1, 3, 6, 8):
            return o, True
    sw, sh = S.calib_image_size
    rotated = (sw > sh) != (size[0] > size[1])
    return (6 if rotated else 1), False


def save_calibration(calib: tuple, frame: str = "sensor", exif_oriented: bool = False,
                     hull: np.ndarray | None = None) -> None:
    """Save K, D (+ board poses). frame="sensor": K, D are in the stored (unrotated) image frame.

    hull: convex hull (N, 2) of every corner used, same frame: where the lens model was
    measured. Measurements outside it are flagged (calibrated_region).
    """
    mtx, dist, rvecs, tvecs = calib
    path = S.calib_dir / S.calib_data
    extra = {} if hull is None else {"hull": np.asarray(hull, np.float64).reshape(-1, 2)}
    np.savez(
        path,
        camMatrix=mtx,
        distCoef=dist,
        rVector=rvecs,
        tVector=tvecs,
        sensorSize=np.array(S.calib_image_size),
        frame=np.array(frame),
        exifOriented=np.array(exif_oriented),
        **extra,
    )


def _calib_path() -> Path:
    path = S.calib_dir / f"{S.calib_data}.npz"
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"{path} not found. Run 03_camera_calibration/calibration_script.py first."
        )
    return path


def load_calibration():
    """K, D, rvecs, tvecs as saved (sensor frame). Use calibration_for_image for photos."""
    calib_data = np.load(_calib_path())
    print(calib_data.files)

    cam_mat = calib_data["camMatrix"]
    dist_coef = calib_data["distCoef"]
    r_vectors = calib_data["rVector"]
    t_vectors = calib_data["tVector"]
    
    return cam_mat, dist_coef, r_vectors, t_vectors


def calibration_for_image(path: str | Path | None, size) -> tuple[np.ndarray, np.ndarray, bool]:
    """(K, D, size_ok) for an upright image (as cv.imread returns it) of `size` (w, h).

    K and D are rotated from the sensor frame to the photo's orientation. size_ok is False
    when the image doesn't come from the calibrated camera mode (other size), then the
    caller should not use D (lens correction from another camera moves points wrongly).
    """
    size = tuple(int(v) for v in size)
    with np.load(_calib_path()) as z:
        K, D = z["camMatrix"], z["distCoef"]
        if "frame" not in z.files:                     # saved before orientation support
            print(f"{S.calib_data}.npz has no orientation info, re-run calibration_script.py; "
                  "using it only for images of exactly the calibrated size")
            return K, D, size == tuple(S.calib_image_size)
        sensor = tuple(int(v) for v in z["sensorSize"])
        exif_oriented = bool(z["exifOriented"])

    o, from_exif = image_orientation(path, size)
    if size != upright_size(o, sensor):
        return K, D, False
    if not from_exif and exif_oriented:
        name = Path(path).name if path is not None else "image"
        cx, cy = K[0, 2], K[1, 2]
        err = 2 * max(abs(cx - (sensor[0] - 1) / 2), abs(cy - (sensor[1] - 1) / 2))
        print(f"{name}: no EXIF orientation, assumed {S.orientation_names[o]}; if the phone "
              f"was turned the other way the principal point is off by up to {err:.0f} px")
    K2, D2 = orient_calibration(K, D, o, sensor)
    return K2, D2, True

def calibrated_region(path: str | Path | None, size) -> np.ndarray | None:
    """Convex hull (N, 2) of the calibration corners in this photo's upright frame.

    None when the calibration file predates the hull (re-run calibration_script.py) or the
    image is not from the calibrated camera mode.
    """
    size = tuple(int(v) for v in size)
    with np.load(_calib_path()) as z:
        if "hull" not in z.files or "sensorSize" not in z.files:
            return None
        hull, sensor = z["hull"], tuple(int(v) for v in z["sensorSize"])
    o, _ = image_orientation(path, size)
    if size != upright_size(o, sensor):
        return None
    return from_sensor(hull, o, sensor)


# ------------------------------------------------------------ edge coverage
def edge_coverage(all_pts: list[np.ndarray], size) -> dict[tuple[str, int], int]:
    """Photos with a corner in each edge segment: {(edge, k): count}, k = 0..EDGE_SEGMENTS-1.

    all_pts: one (N, 2) corner array per photo, in the frame of `size` (w, h) (the sensor
    frame, where portrait and landscape shots meet). Top / bottom segments run left to
    right, left / right segments top to bottom; a frame corner counts for both edges.
    """
    w, h = size
    cov = {(e, k): 0 for e in EDGES for k in range(EDGE_SEGMENTS)}
    for pts in all_pts:
        x, y = np.asarray(pts, np.float64).reshape(-1, 2).T
        seg_x = np.clip((x / w * EDGE_SEGMENTS).astype(int), 0, EDGE_SEGMENTS - 1)
        seg_y = np.clip((y / h * EDGE_SEGMENTS).astype(int), 0, EDGE_SEGMENTS - 1)
        hits = set()
        for edge, near, seg in (("top", y < EDGE_BAND * h, seg_x),
                                ("bottom", y > (1 - EDGE_BAND) * h, seg_x),
                                ("left", x < EDGE_BAND * w, seg_y),
                                ("right", x > (1 - EDGE_BAND) * w, seg_y)):
            hits |= {(edge, int(k)) for k in seg[near]}
        for key in hits:
            cov[key] += 1
    return cov


def missing_edges(cov: dict[tuple[str, int], int]) -> list[str]:
    """Edge segments with fewer than EDGE_MIN_PHOTOS photos, in words."""
    out = []
    for edge in EDGES:
        ks = [k for k in range(EDGE_SEGMENTS) if cov[(edge, k)] < EDGE_MIN_PHOTOS]
        if ks:
            along = "from the left" if edge in ("top", "bottom") else "from the top"
            out.append(f"{edge} edge: segment {', '.join(str(k + 1) for k in ks)} "
                       f"of {EDGE_SEGMENTS} {along}")
    return out


# ------------------------------------------------------------ chessboard detection


def board_object_points() -> np.ndarray:
    """3D board corners (z = 0) in mm: (0,0,0), (s,0,0), ... in detection order."""
    cols, rows = S.chessboard_dim
    obj = np.zeros((cols * rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    return obj * S.checker_square_mm


def _square_px(corners: np.ndarray) -> float:
    """Mean side of one board square in px (distance between neighbouring corners)."""
    cols, rows = S.chessboard_dim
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


def find_board(gray: np.ndarray, method: str | None = S.calib_corner_method) -> np.ndarray | None:
    """Inner chessboard corners of a full-res gray image, (N, 1, 2) float32, or None.

    Detection first runs on a downscaled copy (fast, also rejects images without a
    board). Then the corners are refined at full resolution:
      "sb"     -> findChessboardCornersSB with CALIB_CB_ACCURACY on the full image
      "subpix" -> cornerSubPix with a window scaled to the square size in px
      None     -> no refinement (rough corners scaled up, good enough for coverage)
    """
    dim = S.chessboard_dim
    scale = min(1.0, 2000 / max(gray.shape))   # px; detect on a copy downscaled to this max side (fast gate)
    small = gray if scale == 1.0 else cv.resize(
        gray, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA
    )
    ok, corners = cv.findChessboardCornersSB(small, dim, flags=DETECT_FLAGS)
    if not ok:
        return None
    # pixel-centre aware mapping from the small image back to full res
    corners = ((corners + 0.5) / scale - 0.5).astype(np.float32)
    corners = _canonical_order(corners)

    if method is None:
        return corners
    if method == "sb":
        ok, fine = cv.findChessboardCornersSB(gray, dim, flags=SB_FLAGS)
        return _canonical_order(fine) if ok else None
    if method == "subpix":
        half = int(round(_square_px(corners) * 0.25))   # cornerSubPix half-window = 0.25 × square side
        half = int(np.clip(half, 3, 40))   # px; clamp: 3 (low-res webcams) .. 40 (24 MP phone images)
        return cv.cornerSubPix(gray, corners, (half, half), (-1, -1), S.termination_criteria)
    raise ValueError(f'unknown corner method "{method}", use "sb" or "subpix"')
