import sys
from pathlib import Path

import cv2 as cv
from cv2 import aruco
import numpy as np

# marker_detection.py lives one folder up (shared by several scripts)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibrate import load_calibration
from marker_detection import make_detector, check_marker
from settings import Settings

# load in the calibration data
cam_mat, dist_coef, r_vectors, t_vectors = load_calibration()

MARKER_SIZE = Settings.marker_length_mm # millimeters (measure your printed marker size)

detector = make_detector()

cap = cv.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    gray_frame = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    marker_corners, marker_IDs, reject = detector.detectMarkers(gray_frame)

    if marker_corners:
        rVec, tVec, _ = aruco.estimatePoseSingleMarkers(
            marker_corners, MARKER_SIZE, cam_mat, dist_coef
        )
        total_markers = range(0, marker_IDs.size)
        for ids, corners, i in zip(marker_IDs, marker_corners, total_markers):
            corners = corners.reshape(4, 2)
            ok, reason = check_marker(gray_frame, corners)

            # yellow = valid detection, red = rejected by the checks
            color = Settings.yellow if ok else Settings.red
            cv.polylines(
                frame, [corners.astype(np.int32)], True, color, 4, Settings.line
            )
            # ArUco corner order: top-left, top-right, bottom-right, bottom-left
            top_left, top_right, bottom_right, bottom_left = corners.astype(int)

            # Calculating the distance
            distance = float(np.linalg.norm(tVec[i][0]))
            # Draw the pose of the marker
            point = cv.drawFrameAxes(frame, cam_mat, dist_coef, rVec[i], tVec[i], 4, 4)
            label = f"id: {ids[0]} Dist: {round(distance, 2)}" if ok else f"id: {ids[0]} {reason}"
            cv.putText(
                frame,
                label,
                top_right,
                Settings.font,
                1.3,
                Settings.blue if ok else Settings.red,
                2,
                Settings.line,
            )
            cv.putText(
                frame,
                f"x:{round(tVec[i][0][0],1)} y: {round(tVec[i][0][1],1)} ",
                bottom_right,
                Settings.font,
                1.0,
                Settings.red,
                2,
                Settings.line,
            )
            # print(ids, "  ", corners)
    cv.imshow("frame", frame)
    key = cv.waitKey(1)
    if key == ord("q"):
        break
cap.release()
cv.destroyAllWindows()
