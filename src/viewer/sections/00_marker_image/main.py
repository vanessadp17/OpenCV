import sys
from pathlib import Path

import cv2 as cv
from cv2 import aruco

# settings.py lives one folder up (shared by all scripts)
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from viewer.sections.settings import Settings as S

MARKERS_DIR = S.markers_dir

MARKERS_DIR.mkdir(parents=True, exist_ok=True)

# dictionary to specify type of the marker
marker_dict = aruco.getPredefinedDictionary(S.aruco_dict)

MARKER_SIZE = S.marker_image_px

# white quiet zone around the marker: the detector needs it to find the black border.
MARGIN = S.marker_image_px // S.marker_margin_cells  # pixels

# generating unique IDs using for loop
for id in range(20):  # generating 20 markers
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