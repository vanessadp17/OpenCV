from pathlib import Path

from cv2 import aruco
import cv2 as cv

# project root
ROOT = Path(__file__).resolve().parents[1]


class Settings:
    # ------------------------------------------------------------ shared
    aruco_dict = aruco.DICT_4X4_50
    data_dir = ROOT / "inputs" / "aruco_imgs"
    data_detected_dir = ROOT / "outputs" / "aruco_detected"
    dist_3d_dir = ROOT / "outputs" / "aruco_3d_dist"
    masks_dir = ROOT / "inputs" / "aruco_masks" / "SegmentationClass"
    coco_dir = ROOT / "inputs" / "annotations" / "instances_default.json"
    gap_dir = ROOT / "outputs" / "aruco_gap_measure"
    img_exts = {".png", ".jpg", ".jpeg"}
    images_local_path = "images"
    font = cv.FONT_HERSHEY_PLAIN
    line = cv.LINE_AA
    out_decimals = 2               # decimal places of mm / px values saved to JSON
    # ------------------------------------------------------------ detection (marker_detection.py)
    corner_refinement = {
        "aruco": aruco.CORNER_REFINE_NONE,         # fastest, least precise corners
        "subpix": aruco.CORNER_REFINE_SUBPIX,      # sub-pixel corners, better distances
        "apriltag": aruco.CORNER_REFINE_APRILTAG,  # AprilTag-style refinement
    }
    default_detector = corner_refinement["apriltag"]  # preset used when make_detector() gets no name

    # check_marker(): a detection is rejected if it fails any of these
    min_marker_area_px = 400.0     # px², ~20x20 px marker; smaller = too far away
    min_sharpness = 15000.0        # size-normalised Laplacian variance; tune per camera
    border_margin_px = 10          # corners closer than this to the edge = clipped marker

    # ------------------------------------------------------------ 1. generate_markers
    marker_count = 20            # generates IDs 0 .. marker_count-1
    marker_image_px = 600        # side of the black marker in the PNG, in pixels
                                 # (image resolution only, NOT the printed size)
    marker_margin_cells = 6      # white quiet zone around the marker, in marker cells;
                                 # the detector needs it to find the black border
    markers_dir = ROOT / "src" / "1. generate_markers" / "markers"
    # ------------------------------------------------------------ 2. marker_detection
    yellow = (0, 255, 255)      # yellow = valid detection
    red = (0, 0, 255)           # red = rejected by the checks
    blue = (200, 100, 0)        # label text of a valid detection (BGR)
    # ------------------------------------------------------------ 3. camera_calibration
    checker_board_dim = (8, 6)
    checker_square_mm = 25
    termination_criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    calib_data = "MultiMatrix"
    calib_dir = ROOT / "src" / "4. calib_data"
    green = (0, 255, 0)
    # ------------------------------------------------------------ 5. distance_check
    # Real edge length of the PRINTED black square, in mm (measure with a ruler,
    # white margin not included). Used for distance / pose estimation.
    marker_length_mm = 110.0
