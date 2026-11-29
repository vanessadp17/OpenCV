import os
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from calibrate import (board_object_points, find_board, image_orientation, load_calibration,
                       save_calibration, to_sensor, upright_size)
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
orientations = []   # EXIF orientation of each found image (1 / 3 landscape, 6 / 8 portrait)
any_exif = False    # any image with an EXIF orientation tag (phone photos)

for file in files:
    imagePath = os.path.join(image_dir_path, file)

    image = cv.imread(imagePath)
    if image is None:
        print(f"{file}: could not be read, skipped")
        continue
    # imread returns the photo upright (EXIF applied). Portrait and landscape shots of the same
    # camera mode are the same sensor image turned, so both are accepted
    size = image.shape[1::-1]   # (width, height)
    orientation, from_exif = image_orientation(imagePath, size)
    if size != upright_size(orientation, Settings.calib_image_size):
        print(f"{file}: size {size} != {Settings.calib_image_size} in any orientation "
              "(other camera / photo mode?), skipped")
        continue
    grayScale = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    # detect upright (keeps the corner numbering consistent, see calibrate._canonical_order):
    # downscaled detection + full-res refinement ("sb" or "subpix", see Settings.calib_corner_method)
    corners = find_board(grayScale)
    if corners is None:
        print(f"{file}: board not found, skipped")
        continue

    # calibrate in the sensor frame: corners of every orientation land in one frame
    obj_points_3D.append(obj_3D)
    img_points_2D.append(to_sensor(corners, orientation, Settings.calib_image_size))
    found_files.append(file)
    orientations.append(orientation)
    any_exif |= from_exif
    print(f"{file}: board found ({Settings.orientation_names[orientation]})")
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
portrait = [i for i in keep if orientations[i] in (6, 8)]
landscape = [i for i in keep if orientations[i] in (1, 3)]
print(f"  {len(portrait)} portrait, {len(landscape)} landscape (all calibrated in the "
      f"{W}x{H} sensor frame)")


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

def calibrate_on_board(idx):
    """K, D, intrinsics std-dev of a subset, with the board held at the joint estimate.

    Holding the board fixed means only K, D differ between subsets, so their fits compare
    fairly (a per-subset board estimate would absorb part of the K difference).
    """
    pts3d = [np.float32(board)] * len(idx)
    _, K, D, _, _, std_in, _, _ = cv.calibrateCameraExtended(
        pts3d, [img_points_2D[i] for i in idx], tuple(S.calib_image_size),
        mtx.copy(), dist.copy(), flags=cv.CALIB_USE_INTRINSIC_GUESS,
    )
    return K, D, std_in.ravel()[:4]


def pose_fit(K, D, idx):
    """Per-image reprojection RMS (px) and board distance |tvec| (mm) with a fixed K, D."""
    rms, dist_mm = [], []
    for i in idx:
        _, rv, tv = cv.solvePnP(np.float32(board), img_points_2D[i], K, D)
        proj, _ = cv.projectPoints(np.float32(board), rv, tv, K, D)
        rms.append(np.sqrt(np.mean(np.sum((proj - img_points_2D[i]) ** 2, axis=-1))))
        dist_mm.append(np.linalg.norm(tv))
    return np.array(rms), np.array(dist_mm)


# Portrait vs landscape: the lens model is the same in theory, but an iPhone's OIS / sensor
# shift could settle a little differently with gravity. Calibrate each group alone, then ask
# (1) cross-fit: does each group's K, D fit the other group's photos about as well as its own?
# (2) effect: how much does the combined calibration change the board distance (the distance
# check is the measurement most sensitive to K; the gap measure is far less sensitive)?
n_min = S.calib_orient_min_images
if min(len(portrait), len(landscape)) >= n_min:
    groups = {"portrait": portrait, "landscape": landscape}
    own = {name: calibrate_on_board(idx) for name, idx in groups.items()}
    (Kp, _, sp), (Kl, _, sl) = own["portrait"], own["landscape"]
    vp = np.array([Kp[0, 0], Kp[1, 1], Kp[0, 2], Kp[1, 2]])
    vl = np.array([Kl[0, 0], Kl[1, 1], Kl[0, 2], Kl[1, 2]])
    sigmas = np.abs(vp - vl) / np.sqrt(sp ** 2 + sl ** 2)
    print("\nPortrait vs landscape (sensor frame, each group calibrated alone on the joint board)")
    print("  info only (OpenCV's sigma assumes a perfect model, it overstates differences):")
    for name, a, b, k in zip(("fx", "fy", "cx", "cy"), vp, vl, sigmas):
        print(f"    {name}: {a:.1f} vs {b:.1f}  diff {a - b:+.1f} px = {k:.1f} sigma")

    fit_lim, dist_lim = S.calib_orient_crossfit_px, S.calib_orient_dist_pct
    crossfit_ok = effect_ok = True
    effects = {}
    print(f"  cross-fit (median per-image RMS, own K vs other group's K; limit +{fit_lim} px "
          f"at {S.calib_ref_width} px width):")
    for name, idx in groups.items():
        other = "landscape" if name == "portrait" else "portrait"
        rms_own, d_own = pose_fit(*own[name][:2], idx)
        rms_other, _ = pose_fit(*own[other][:2], idx)
        _, d_joint = pose_fit(mtx, dist, idx)
        extra = (np.median(rms_other) - np.median(rms_own)) / px_scale   # px at calib_ref_width
        change = np.abs(d_joint / d_own - 1) * 100
        crossfit_ok &= extra <= fit_lim
        effect_ok &= np.median(change) <= dist_lim
        effects[name] = (change, np.abs(d_joint - d_own))
        print(f"    {name} photos: {np.median(rms_own):.3f} px own, {np.median(rms_other):.3f} px "
              f"with {other} K -> {extra:+.3f} px at {S.calib_ref_width} px width")
    print(f"  effect of the combined calibration on board distance (limit {dist_lim} % median):")
    for name, (change, diff_mm) in effects.items():
        print(f"    {name} photos: median {np.median(change):.2f} % ({np.median(diff_mm):.1f} mm), "
              f"max {change.max():.2f} % ({diff_mm.max():.1f} mm)")

    if crossfit_ok and effect_ok:
        print("  one calibration is valid for both orientations")
    if not crossfit_ok:
        print(f"  cross-fit > +{fit_lim} px: the groups need different K. Usually too little board "
              "tilt or very different distances per group: shoot more 40-60 deg tilted shots in "
              "both orientations, at mixed distances, and run again")
    if not effect_ok:
        print(f"  combined calibration changes the distance by > {dist_lim} %: if it stays after "
              "re-shooting, shoot the marker photos in one orientation only")
elif any_exif:                 # phone photos: say why the check did not run
    print(f"\nPortrait vs landscape check skipped: needs >= {n_min} images of each "
          f"(have {len(portrait)} portrait, {len(landscape)} landscape)")

if ret < rms_good:
    print("Calibration quality: good")
elif ret < rms_ok:
    print("Calibration quality: acceptable")
else:
    print("Calibration quality: poor, remove the flagged images and run again")

print("dumping the data into one files using numpy ")
save_calibration((mtx, dist, rvecs, tvecs), exif_oriented=any_exif)

print("-------------------------------------------")

print("loading data stored using numpy savez function\n \n \n")

load_calibration()

print("loaded calibration data successfully")