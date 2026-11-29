import sys
from pathlib import Path

import cv2 as cv
from cv2 import aruco

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))   # src/ on the path
from viewer.sections.settings import Settings as S

MARKERS_DIR = S.markers_dir

MARKERS_DIR.mkdir(parents=True, exist_ok=True)

# dictionary to specify type of the marker
marker_dict = aruco.getPredefinedDictionary(S.aruco_dict)

MARKER_SIZE = 600   # px; side of the black marker in the PNG (resolution only, NOT the printed size)

# white quiet zone around the marker: the detector needs it to find the black border.
MARGIN = MARKER_SIZE // 6  # px; 6 = marker cells (4x4 bits + border), so 1 cell

# generating unique IDs using for loop
for id in range(S.marker_count):  # IDs 0 .. marker_count-1
    # using funtion to draw a marker
    marker_image = aruco.generateImageMarker(marker_dict, id, MARKER_SIZE)
    marker_image = cv.copyMakeBorder(
        marker_image, MARGIN, MARGIN, MARGIN, MARGIN, cv.BORDER_CONSTANT, value=255
    )
    cv.imshow("img", marker_image)
    out = MARKERS_DIR / f"marker_{id}.png"
    cv.imwrite(str(out), marker_image)
    # cv.waitKey(0)
    # break