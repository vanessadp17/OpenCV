import sys
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from viewer.sections.marker_detection import make_detector, check_marker
from viewer.sections.settings import Settings as S

# detect the marker
detector = make_detector()

# utilizes default camera/webcam driver
cap = cv.VideoCapture(0)

# iterate through multiple frames, in a live video feed
while True:
    ret, frame = cap.read()
    if not ret:
        break
    # turning the frame to grayscale-only (for efficiency)
    gray_frame = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    marker_corners, marker_IDs, reject = detector.detectMarkers(gray_frame)
    # getting corners of markers
    if marker_corners:
        for ids, corners in zip(marker_IDs, marker_corners):
            corners = corners.reshape(4, 2)
            ok, reason = check_marker(gray_frame, corners)

            # yellow = valid detection, red = rejected by the checks
            color = S.yellow if ok else S.red
            cv.polylines(
                frame, [corners.astype(np.int32)], True, color, 4, S.line
            )
            # ArUco corner order: top-left, top-right, bottom-right, bottom-left
            top_left, top_right, bottom_right, bottom_left = corners.astype(int)

            label = f"id: {ids[0]}" if ok else f"id: {ids[0]} {reason}"
            cv.putText(
                frame,
                label,
                top_right,
                S.font,
                1.3,
                S.blue if ok else S.red,
                2,
                S.line,
            )
            # print(ids, "  ", corners)
    cv.imshow("frame", frame)
    key = cv.waitKey(1)
    if key == ord("q"):
        break
cap.release()
cv.destroyAllWindows()
