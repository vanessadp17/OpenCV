import sys
from pathlib import Path

import cv2 as cv
from cv2 import aruco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from viewer.sections.calibrate import calibration_for_image
from viewer.sections.geometry import draw_scale
from viewer.sections.marker_detection import make_detector, check_marker
from viewer.sections.settings import Settings as S
from viewer.sections.utils import check_dir

INPUT_DIR = S.data_dir
OUTPUT_DIR = S.dist_3d_dir
IMAGE_EXTS = S.img_exts
SHOW = "--show" in sys.argv               # `uv run main_img.py --show` to preview each result

check_dir(INPUT_DIR)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MARKER_SIZE = S.marker_length_mm
# detect the marker
detector = make_detector()


def calculate_distance(corners: np.ndarray, cam_mat: np.ndarray, dist_coef: np.ndarray) -> float | None:
    """Straight-line distance (mm) from the camera to the marker centre.

    corners: the 4 detected corners, shape (4, 2), in ArUco order.
    cam_mat, dist_coef: calibration in this image's orientation (calibration_for_image).
    Returns None if the pose could not be estimated.
    """
    _, tVec, _ = aruco.estimatePoseSingleMarkers(
        corners, MARKER_SIZE, cam_mat, dist_coef
    )
    return float(np.linalg.norm(tVec)) 
 

def process_image(path: Path) -> None:
    """Detect markers in one image, print and draw their distance, save the result."""
    # IMREAD_COLOR so grayscale images become BGR and the coloured text shows up
    frame = cv.imread(str(path), cv.IMREAD_COLOR)
    if frame is None:
        print(f"{path.name}: could not read, skipped")
        return
    gray_frame = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    # K, D rotated to this photo's orientation (portrait / landscape)
    img_size = (frame.shape[1], frame.shape[0])
    cam_mat, dist_coef, size_ok = calibration_for_image(path, img_size)
    if not size_ok:
        # lens correction of another camera / resolution moves points wrongly; K is not
        # this camera's either, so the distance is only a rough estimate
        calib_w, calib_h = S.calib_image_size
        print(f"{path.name}: {img_size[0]}x{img_size[1]} != calibration {calib_w}x{calib_h} "
              "in any orientation, lens correction skipped, distance unreliable")
        dist_coef = np.zeros_like(dist_coef)

    marker_corners, marker_IDs, _ = detector.detectMarkers(gray_frame)
    if marker_IDs is None:
        print(f"{path.name}: no markers")
        return

    # scale lines/text with the image so they stay readable on large photos
    out = frame.copy()
    scale, thickness = draw_scale(out)

    for ids, corners in zip(marker_IDs, marker_corners):
        pts = corners.reshape(4, 2)
        ok, reason = check_marker(gray_frame, pts)
        top_left, top_right, bottom_right, bottom_left = pts.astype(int)

        if ok:
            distance = calculate_distance(corners, cam_mat, dist_coef)
            label = f"id: {ids[0]} Dist: {distance:.0f} mm"
            print(f"{path.name}: id {ids[0]} -> {distance:.0f} mm")
        else:
            label = f"id: {ids[0]} {reason}"
            print(f"{path.name}: id {ids[0]} rejected ({reason})")

        color = S.yellow if ok else S.red
        cv.polylines(frame, [pts.astype(np.int32)], True, color, thickness, S.line)
        cv.putText(
            frame,
            label,
            tuple(top_left),
            S.font,
            1.3 * scale,
            S.blue if ok else S.red,
            thickness,
            S.line,
        )
    out_path = OUTPUT_DIR / f"{path.stem}_dist{path.suffix}"
    cv.imwrite(str(out_path), frame)

    if SHOW:
        cv.imshow("frame", frame)
        if cv.waitKey(0) == ord("q"):   # any key = next image, q = quit
            raise SystemExit


def main() -> None:
    image_paths = sorted(p for p in INPUT_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not image_paths:
        print(f"No images found in {INPUT_DIR}")
        return

    try:
        for path in image_paths:
            process_image(path)
    finally:
        if SHOW:
            cv.destroyAllWindows()


if __name__ == "__main__":
    main()
