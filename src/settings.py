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
    images_path = ROOT / "src" / "3.1 camera_calibration" / "images"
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
    calib_device = "webcam"
    calib_data = f"MultiMatrix_{calib_device}"
    calib_dir = ROOT / "src" / "4. calib_data"
    green = (0, 255, 0)
    image_sizes = {
        "webcam" : (1920, 1080),
        "iphone" : (4284, 5712),
        "app" : (377, 495),
    }
    calib_image_size = image_sizes[calib_device]
    lens_shift_samples = 50          # points per image edge when measuring distortion shift
    lens_shift_negligible_px = 0.5   # px at calib_ref_width; max undistortion shift below this -> lens correction not needed

    # calibrate.find_board(): checkerboard detection + corner refinement
    calib_corner_method = "subpix"   # "subpix": cornerSubPix with a window scaled to the square size
                                     # "sb": findChessboardCornersSB on full res (own sub-pixel fit,
                                     # ~20x slower at 24 MP). On synthetic 24 MP tests subpix was
                                     # more accurate; A/B both on real photos and keep the lower RMS
    calib_detect_max_side = 2000     # px; detection first runs on a copy downscaled to this (fast gate)
    chessboard_detect_flags = cv.CALIB_CB_NORMALIZE_IMAGE | cv.CALIB_CB_EXHAUSTIVE
    chessboard_sb_flags = cv.CALIB_CB_NORMALIZE_IMAGE | cv.CALIB_CB_EXHAUSTIVE | cv.CALIB_CB_ACCURACY
    calib_subpix_win_frac = 0.25     # cornerSubPix half-window = this × square side in px
    calib_subpix_win_min = 3         # px; half-window clamp (low-res webcams)
    calib_subpix_win_max = 40        # px; half-window clamp (24 MP phone images)

    # calibration_script.py: automatic outlier pruning
    calib_prune_k = 2.0              # drop images with error > k × median error ...
    calib_prune_abs_px = 0.5         # ... and > this absolute error (px at calib_ref_width)
    calib_min_images = 10            # never prune below this many images

    # calibration_script.py: quality limits, in px at calib_ref_width image width. They are
    # scaled by (image width / calib_ref_width): the same angular accuracy is more px on a
    # 4284 px iPhone photo than on a 1920 px webcam frame
    calib_ref_width = 1920
    calib_rms_good = 0.5             # overall RMS below = good
    calib_rms_ok = 1.0               # overall RMS below = acceptable; also the per-image flag

    # calibration_script.py: "release object" calibration (cv.calibrateCameraRO). Also
    # estimates the real corner positions of the printed board, so print / paper errors don't
    # end up in the camera model. The board scale stays fixed by the first row's end points
    calib_release_object = True
    calib_ro_criteria = (cv.TERM_CRITERIA_COUNT + cv.TERM_CRITERIA_EPS, 100, 1e-9)
    calib_board_warn_mm = 0.3        # board correction above this = poor print, reprint the board

    # calibration_script.py: distortion check
    calib_edge_frac = 0.10           # warn if no corner gets within this fraction of the image edge

    # vet_iphone_images.py: vet native iPhone photos before calibration
    iphone_inbox_dir = images_path / "iphone_inbox"         # drop AirDropped photos here
    iphone_accepted_dir = images_path / "iphone"            # = calibration input
    iphone_rejected_dir = images_path / "iphone_rejected"
    iphone_originals_dir = images_path / "iphone_originals"  # HEIC originals after conversion
    heic_exts = {".heic", ".heif"}
    vet_max_edge_px = 5.0            # px; mean board edge width (cv.estimateChessboardSharpness) at
                                     # full res, above = blurry. Sharp 24 MP shots measure ~2-4 px
                                     # (OpenCV's "< 3 px" assumes ~1-2 MP); tune with the printed values
    vet_focal_guess_frac = 1.0       # rough focal length = this × image width (iPhone 1x lens),
                                     # only used to estimate the board tilt
    vet_tilt_deg = 25.0              # deg; board tilted more than this counts as a "tilted" shot
    vet_close_board_frac = 0.35      # board hull area / image area above this = "close" shot
    vet_coverage_grid = (3, 3)       # (cols, rows) image regions that must all contain corners
    vet_min_cell_corners = 20        # corners (over all images) needed for a region to be covered
    vet_min_images = 15              # accepted images wanted
    vet_min_tilted = 4               # tilted shots wanted
    vet_min_close = 3                # close shots wanted
    vet_map_max_side = 1000          # px; longest side of the saved coverage map
    vet_map_path = ROOT / "outputs" / "calib_coverage_iphone.png"
    vet_map_alpha = 0.35             # opacity of the red fill on uncovered regions
    # 3.2 chessboard_image/generate_checkerboard.py: exact printable target (A4 landscape)
    board_pdf_path = ROOT / "src" / "3.2 chessboard_image" / "Checkerboard-A4-25mm-8x6.pdf"
    board_page_mm = (297.0, 210.0)   # A4 landscape (width, height)
    board_ruler_mm = 100.0           # scale-check bar, printed vertically right of the board
    board_ruler_tick_mm = 10.0       # tick spacing on that bar
    board_quiet_mm = 8.0             # white zone around the board, no ruler / text inside it
    board_print_margin_mm = 5.0      # keep content this far from the paper edge (printer limit)
    # ------------------------------------------------------------ 5. distance_check
    # Real edge length of the PRINTED black square, in mm (measure with a ruler,
    # white margin not included). Used for distance / pose estimation.
    marker_length_mm = 110.0
