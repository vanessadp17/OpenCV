import sys
from pathlib import Path

import cv2 as cv
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from geometry import draw_scale
from marker_detection import make_detector, check_marker
from settings import Settings
from utils import check_dir

INPUT_DIR = Settings.data_dir
OUTPUT_DIR = Settings.data_detected_dir
IMAGE_EXTS = Settings.img_exts
SHOW = "--show" in sys.argv               # `uv run main_img.py --show` to preview each result

check_dir(INPUT_DIR)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# detect the marker
detector = make_detector()

def annotate(frame: np.ndarray, gray: np.ndarray) -> tuple[int, int]:
    """Detect, check and draw markers on `frame`. Returns (valid, rejected) counts."""
    marker_corners, marker_IDs, reject = detector.detectMarkers(gray)
    if marker_IDs is None:
        return 0, 0

    # scale lines/text with the image so they stay readable on large photos
    out = frame.copy()
    scale, thickness = draw_scale(out)

    valid = rejected = 0
    for ids, corners in zip(marker_IDs, marker_corners):
        corners = corners.reshape(4, 2)
        ok, reason = check_marker(gray, corners)
        valid += ok
        rejected += not ok

        # yellow = valid detection, red = rejected by the checks
        color = Settings.yellow if ok else Settings.red
        cv.polylines(frame, [corners.astype(np.int32)], True, color, thickness, Settings.line)

        # ArUco corner order: top-left, top-right, bottom-right, bottom-left
        top_left, top_right, bottom_right, bottom_left = corners.astype(int)

        label = f"id: {ids[0]}" if ok else f"id: {ids[0]} {reason}"
        cv.putText(
            frame,
            label,
            tuple(top_left),
            Settings.font,
            1.3 * scale,
            Settings.blue if ok else Settings.red,
            thickness,
            Settings.line,
        )
    return valid, rejected


image_paths = sorted(p for p in INPUT_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTS)
if not image_paths:
    print(f"No images found in {INPUT_DIR}")

for path in image_paths:
    # IMREAD_COLOR so grayscale images become BGR and the coloured boxes show up
    frame = cv.imread(str(path), cv.IMREAD_COLOR)
    if frame is None:
        print(f"{path.name}: could not read, skipped")
        continue
    gray_frame = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    valid, rejected = annotate(frame, gray_frame)
    print(f"{path.name}: {valid} valid, {rejected} rejected")

    out_path = OUTPUT_DIR / f"{path.stem}_detected{path.suffix}"
    cv.imwrite(str(out_path), frame)

    if SHOW:
        cv.imshow("frame", frame)
        if cv.waitKey(0) == ord("q"):   # any key = next image, q = quit
            break

if SHOW:
    cv.destroyAllWindows()
