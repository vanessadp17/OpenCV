import os
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from calibrate import load_calibration, save_calibration
from settings import Settings
from utils import check_dir

# Chess/checker board size, dimensions
CHESS_BOARD_DIM = Settings.checker_board_dim

# The size of squares in the checker board design.
SQUARE_SIZE = Settings.checker_square_mm  # millimeters (change it according to printed size)

# termination criteria
criteria = Settings.termination_criteria

calib_data_path  = Settings.calib_dir
check_dir(calib_data_path)

# prepare object points, i.e. (0,0,0), (1,0,0), (2,0,0) ....,(6,5,0)
obj_3D = np.zeros((CHESS_BOARD_DIM[0] * CHESS_BOARD_DIM[1], 3), np.float32)

obj_3D[:, :2] = np.mgrid[0 : CHESS_BOARD_DIM[0], 0 : CHESS_BOARD_DIM[1]].T.reshape(
    -1, 2
)
obj_3D *= SQUARE_SIZE
print(obj_3D)

# Arrays to store object points and image points from all the given images.
obj_points_3D = []  # 3d point in real world space
img_points_2D = []  # 2d points in image plane

# The images directory path
image_dir_path = Settings.images_local_path

if not os.path.isdir(image_dir_path):
    raise SystemExit(f'"{image_dir_path}" not found. Run capture_images.py first.')

files = os.listdir(image_dir_path)  # list of names of all the files present

found_files = []    # images where the board was found, same order as the points

for file in files:
    imagePath = os.path.join(image_dir_path, file)

    image = cv.imread(imagePath)
    grayScale = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    ret, corners = cv.findChessboardCorners(grayScale, CHESS_BOARD_DIM, None)
    if not ret:
        print(f"{file}: board not found, skipped")
        continue

    obj_points_3D.append(obj_3D)
    corners2 = cv.cornerSubPix(grayScale, corners, (3, 3), (-1, -1), criteria)
    img_points_2D.append(corners2)
    img = cv.drawChessboardCorners(image, CHESS_BOARD_DIM, corners2, ret)
    found_files.append(file)
    print(f"{file}: board found")
print(f"\nBoard found in {len(found_files)} of {len(files)} images")
ret, mtx, dist, rvecs, tvecs = cv.calibrateCamera(
    obj_points_3D, img_points_2D, grayScale.shape[::-1], None, None
)
print("calibrated")

# Reprojection error: how far (in px) the detected corners are from where the
# calibrated model puts them. < 0.5 px is good, > 1 px means something is off.
print(f"\nOverall reprojection error (RMS): {ret:.3f} px")
for file, obj, img_pts, rvec, tvec in zip(found_files, obj_points_3D, img_points_2D, rvecs, tvecs):
    projected, _ = cv.projectPoints(obj, rvec, tvec, mtx, dist)
    err = np.sqrt(np.mean(np.sum((img_pts - projected) ** 2, axis=2)))
    flag = "  <- consider removing (blurry / bent board?)" if err > 1.0 else ""
    print(f"  {file}: {err:.3f} px{flag}")

if ret < 0.5:
    print("Calibration quality: good")
elif ret < 1.0:
    print("Calibration quality: acceptable")
else:
    print("Calibration quality: poor, remove the flagged images and run again")

print("dumping the data into one files using numpy ")
save_calibration((mtx, dist, rvecs, tvecs))

print("-------------------------------------------")

print("loading data stored using numpy savez function\n \n \n")

load_calibration()

print("loaded calibration data successfully")
