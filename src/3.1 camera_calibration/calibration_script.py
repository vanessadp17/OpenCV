import os
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from calibrate import board_object_points, find_board, load_calibration, save_calibration
from geometry import undistort
from settings import Settings
from utils import check_dir

calib_data_path  = Settings.calib_dir
check_dir(calib_data_path)

# board corners in mm: (0,0,0), (s,0,0), (2s,0,0) ... (s = Settings.checker_square_mm)
obj_3D = board_object_points()

# Arrays to store object points and image points from all the given images.
obj_points_3D = []  # 3d point in real world space
img_points_2D = []  # 2d points in image plane

# The images directory path
image_dir_path = f"{Settings.images_path}/{Settings.calib_device}"

if not os.path.isdir(image_dir_path):
    raise SystemExit(f'"{image_dir_path}" not found. Run capture_images.py first.')

# only image files (.png / .jpg / .jpeg), so .DS_Store or .HEIC don't crash imread
files = sorted(
    f for f in os.listdir(image_dir_path)
    if Path(f).suffix.lower() in Settings.img_exts
)
if not files:
    raise SystemExit(f'No {sorted(Settings.img_exts)} images in "{image_dir_path}".')

found_files = []    # images where the board was found, same order as the points

for file in files:
    imagePath = os.path.join(image_dir_path, file)

    image = cv.imread(imagePath)
    if image is None:
        print(f"{file}: could not be read, skipped")
        continue
    # all images must share one size/orientation, the camera matrix is only valid for it
    size = image.shape[1::-1]   # (width, height)
    if size != tuple(Settings.calib_image_size):
        print(f"{file}: size {size} != {Settings.calib_image_size} (wrong orientation?), skipped")
        continue
    grayScale = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    # downscaled detection + full-res refinement ("sb" or "subpix", see Settings.calib_corner_method)
    corners = find_board(grayScale)
    if corners is None:
        print(f"{file}: board not found, skipped")
        continue

    obj_points_3D.append(obj_3D)
    img_points_2D.append(corners)
    found_files.append(file)
    print(f"{file}: board found")
print(f"\nBoard found in {len(found_files)} of {len(files)} images "
      f'(corner method "{Settings.calib_corner_method}")')
if not found_files:
    raise SystemExit("No usable images, nothing to calibrate.")


S = Settings
W, H = S.calib_image_size
# px limits are given at calib_ref_width image width, scale them to this camera
px_scale = W / S.calib_ref_width
rms_good, rms_ok = S.calib_rms_good * px_scale, S.calib_rms_ok * px_scale
cols = S.checker_board_dim[0]


def calibrate(obj_pts, img_pts):
    """Calibrate; returns rms, K, D, rvecs, tvecs, intrinsics std-dev, per-image RMS, board points.

    With calib_release_object the board corners are estimated too (cv.calibrateCameraRO), so a
    slightly wrong print does not bend the camera model. The board's first-row end corner
    (index cols-1) is held fixed with the first corner, which keeps the board scale in mm.
    """
    size = tuple(S.calib_image_size)
    if S.calib_release_object:
        rms, K, D, rv, tv, board, std_in, _, _, per_view = cv.calibrateCameraROExtended(
            obj_pts, img_pts, size, cols - 1, None, None, criteria=S.calib_ro_criteria
        )
        board = board.reshape(-1, 3)
    else:
        rms, K, D, rv, tv, std_in, _, per_view = cv.calibrateCameraExtended(
            obj_pts, img_pts, size, None, None
        )
        board = obj_3D
    return rms, K, D, rv, tv, std_in.ravel(), per_view.ravel(), board


# Automatic outlier pruning: an image far worse than the others (blur, bent board,
# wrong detection) drags the whole model off. Drop the worst one, recalibrate, repeat.
keep = list(range(len(found_files)))
while True:
    ret, mtx, dist, rvecs, tvecs, std_in, per_view, board = calibrate(
        [obj_points_3D[i] for i in keep], [img_points_2D[i] for i in keep]
    )
    limit = max(S.calib_prune_k * np.median(per_view), S.calib_prune_abs_px * px_scale)
    worst = int(np.argmax(per_view))
    if per_view[worst] <= limit or len(keep) <= S.calib_min_images:
        break
    print(f"pruned {found_files[keep[worst]]}: {per_view[worst]:.3f} px > {limit:.3f} px, recalibrating")
    del keep[worst]
print(f"calibrated with {len(keep)} of {len(found_files)} images"
      f"{' (board shape estimated too)' if S.calib_release_object else ''}")


def at_ref(px: float) -> str:
    """px value + the same value at calib_ref_width, e.g. '1.340 px (0.600 px at 1920 px width)'."""
    if px_scale == 1.0:
        return f"{px:.3f} px"
    return f"{px:.3f} px ({px / px_scale:.3f} px at {S.calib_ref_width} px width)"


# Reprojection error: how far (in px) the detected corners are from where the
# calibrated model puts them. Limits scale with the image width (see Settings.calib_rms_*).
print(f"\nOverall reprojection error (RMS): {at_ref(ret)}")
for i, err in zip(keep, per_view):
    flag = "  <- consider removing (blurry / bent board?)" if err > rms_ok else ""
    print(f"  {found_files[i]}: {err:.3f} px{flag}")
if len(keep) <= S.calib_min_images and per_view.max() > limit:
    print(f"  (pruning stopped at calib_min_images = {S.calib_min_images}, shoot more images)")

# How far the real (printed) board is from the ideal grid, as estimated by calibrateCameraRO
if S.calib_release_object:
    dev = board - obj_3D
    in_plane = np.linalg.norm(dev[:, :2], axis=1)   # print error (squares not where they should be)
    bend = np.abs(dev[:, 2])                         # board not flat (paper bulging / curling)
    for name, d, fix in [
        ("in-plane (print)", in_plane, "the print is not an exact grid: reprint with "
                                       "3.2 chessboard_image/generate_checkerboard.py at 100 %"),
        ("out-of-plane (bend)", bend, "the board is not flat: glue it onto something rigid"),
    ]:
        k = int(np.argmax(d))
        print(f"\nBoard correction {name}: max {d.max():.2f} mm (corner row {k // cols}, col {k % cols})")
        if d.max() > S.calib_board_warn_mm:
            print(f"  > {S.calib_board_warn_mm} mm: {fix}")

# How well the data pins down the camera: 1-sigma uncertainty of each intrinsic.
# Large values (e.g. > 1 % of fx, or cx/cy > ~10 px) = not enough tilted / edge shots.
fx_s, fy_s, cx_s, cy_s = std_in[:4]
print(f"\nfx = {mtx[0, 0]:.1f} ± {fx_s:.1f}   fy = {mtx[1, 1]:.1f} ± {fy_s:.1f}   "
      f"(fx/fy = {mtx[0, 0] / mtx[1, 1]:.4f})")
print(f"cx = {mtx[0, 2]:.1f} ± {cx_s:.1f}   cy = {mtx[1, 2]:.1f} ± {cy_s:.1f}")
print(f"dist = {np.round(dist.ravel(), 4)}")

# Lens distortion size: how far undistortion moves points. Measured on the detected corners
# (where the model has data) and on the image border (extrapolated if no corner gets there).
all_corners = np.concatenate([img_points_2D[i].reshape(-1, 2) for i in keep]).astype(np.float32)
data_shift = np.linalg.norm(undistort(all_corners, mtx, dist) - all_corners, axis=1).max()
t = np.linspace(0, 1, S.lens_shift_samples)
xs, ys = t * (W - 1), t * (H - 1)
border = np.concatenate([
    np.stack([xs, np.zeros_like(xs)], 1), np.stack([xs, np.full_like(xs, H - 1)], 1),
    np.stack([np.zeros_like(ys), ys], 1), np.stack([np.full_like(ys, W - 1), ys], 1),
]).astype(np.float32)
border_shift = np.linalg.norm(undistort(border, mtx, dist) - border, axis=1).max()

edge_x, edge_y = S.calib_edge_frac * W, S.calib_edge_frac * H
missing = [side for side, reached in [
    ("left", all_corners[:, 0].min() < edge_x), ("right", all_corners[:, 0].max() > W - edge_x),
    ("top", all_corners[:, 1].min() < edge_y), ("bottom", all_corners[:, 1].max() > H - edge_y),
] if not reached]

print(f"\nMax lens-correction shift where the corners are: {data_shift:.2f} px")
print(f"Max lens-correction shift on the image border:   {border_shift:.2f} px"
      f"{'  (extrapolated, no corners there)' if missing else ''}")
if missing:
    print(f"  no corner within {S.calib_edge_frac:.0%} of the {', '.join(missing)} edge: distortion "
          "is not constrained there. Shoot close shots with the board in the image corners")
if max(data_shift, border_shift) < S.lens_shift_negligible_px * px_scale:
    print("Lens distortion is negligible at this resolution, correction barely matters")
else:
    print("Lens distortion is significant, keep lens correction on")

if ret < rms_good:
    print("Calibration quality: good")
elif ret < rms_ok:
    print("Calibration quality: acceptable")
else:
    print("Calibration quality: poor, remove the flagged images and run again")

print("dumping the data into one files using numpy ")
save_calibration((mtx, dist, rvecs, tvecs))

print("-------------------------------------------")

print("loading data stored using numpy savez function\n \n \n")

load_calibration()

print("loaded calibration data successfully")