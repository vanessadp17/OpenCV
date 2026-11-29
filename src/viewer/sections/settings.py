from pathlib import Path

from cv2 import aruco
import cv2 as cv

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT.parent / "inputs"
OUTPUTS = ROOT.parent / "outputs"
VIEWER = ROOT / "viewer"
SECTIONS = VIEWER / "sections"
MARKER_IMAGE = SECTIONS / "00_marker_image"
MARKER_DETECTION = SECTIONS / "01_marker_detection"
CHESSBOARD_IMAGE = SECTIONS / "02_chessboard_image"
CAMERA_CALIBRATION = SECTIONS / "03_camera_calibration"
CALIB_DATA = SECTIONS / "04_calib_data"
MARKER_DISTANCE = SECTIONS / "05_marker_distance"
GAP_MEASURE = SECTIONS / "06_gap_measure"


class Settings:
    # ------------------------------------------------------------ shared
    aruco_dict = aruco.DICT_4X4_50
    data_dir = INPUTS / "aruco_imgs"
    data_detected_dir = OUTPUTS / "aruco_detected"
    dist_3d_dir = OUTPUTS / "aruco_3d_dist"
    coco_dir = INPUTS / "annotations" / "instances_default.json"
    gap_dir = OUTPUTS / "aruco_gap_measure"
    img_exts = {".png", ".jpg", ".jpeg"}
    font = cv.FONT_HERSHEY_PLAIN
    line = cv.LINE_AA
    out_decimals = 2               # decimal places of mm / px values saved to JSON
    yellow = (0, 255, 255)         # BGR; valid detection
    red = (0, 0, 255)              # BGR; rejected by the checks
    blue = (200, 100, 0)           # BGR; label text of a valid detection
    green = (0, 255, 0)            # BGR
    # ------------------------------------------------------------ 00_marker_image
    marker_count = 20              # main.py generates IDs 0 .. marker_count-1
    markers_dir = MARKER_IMAGE / "markers"
    # Real edge length of the PRINTED black square, in mm (measure with a ruler,
    # white margin not included). generate_marker.py prints it at this size;
    # 05_marker_distance / 06_gap_measure use it for distance / pose / mm scale.
    marker_length_mm = 110.0
    marker_pdf_id = 0              # generate_marker.py: marker ID to print (--id N overrides)
    marker_pdf_name = "Marker-A4-{mm:g}mm-id{id}.pdf"     # {mm}, {id} filled in per marker
    marker_pdf_path = MARKER_IMAGE / marker_pdf_name.format(mm=marker_length_mm, id=marker_pdf_id)
    # ------------------------------------------------------------ 01_marker_detection
    min_sharpness = 15000.0        # check_marker(): size-normalised Laplacian variance below
                                   # this = blurry; tune per camera
    # ------------------------------------------------------------ 02_chessboard_image
    chessboard_dim = (8, 6)        # inner corners (cols, rows) of the printed board
    checker_square_mm = 25         # printed square side; set to the measured size
    board_pdf_path = CHESSBOARD_IMAGE / "Chessboard-A4-25mm-8x6.pdf"
    # ------------------------------------------------------------ 03_camera_calibration
    termination_criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    calib_device = "iphone"
    # (width, height) of the SENSOR frame = the image as stored, before EXIF rotation.
    # iPhone photos are stored 5712x4284 for both portrait and landscape shots; the EXIF
    # Orientation tag says how to turn them. Calibration runs in this frame and K / D are
    # rotated to each photo's orientation when measuring (calibrate.calibration_for_image)
    image_sizes = {
        "webcam" : (1920, 1080),
        "iphone" : (5712, 4284),
        "app" : (377, 495),
    }
    calib_image_size = image_sizes[calib_device]
    orientation_names = {           # EXIF Orientation -> how the phone was held
        1: "landscape",
        3: "landscape (flipped)",
        6: "portrait",
        8: "portrait (flipped)",
    }
    calib_corner_method = "subpix"   # "subpix": cornerSubPix with a window scaled to the square size
                                     # "sb": findChessboardCornersSB on full res (own sub-pixel fit,
                                     # ~20x slower at 24 MP). On synthetic 24 MP tests subpix was
                                     # more accurate; A/B both on real photos and keep the lower RMS
    # "release object" calibration (cv.calibrateCameraRO). Also estimates the real corner
    # positions of the printed board, so print / paper errors don't end up in the camera
    # model. The board scale stays fixed by the first row's end points
    calib_release_object = True
    images_path = CAMERA_CALIBRATION / "images"
    # vet_iphone_images.py: vet native iPhone photos before calibration
    iphone_inbox_dir = images_path / "iphone_inbox"         # drop AirDropped photos here
    iphone_accepted_dir = images_path / "iphone"            # = calibration input
    iphone_rejected_dir = images_path / "iphone_rejected"
    iphone_originals_dir = images_path / "iphone_originals"  # HEIC originals after conversion
    vet_max_edge_px = 5.0            # px; mean board edge width (cv.estimateChessboardSharpness) at
                                     # full res, above = blurry. Sharp 24 MP shots measure ~2-4 px
                                     # (OpenCV's "< 3 px" assumes ~1-2 MP); tune with the printed values
    vet_map_path = OUTPUTS / "calib_coverage_iphone.png"
    # ------------------------------------------------------------ 04_calib_data
    calib_data = f"MultiMatrix_{calib_device}"
    calib_dir = CALIB_DATA
    # ------------------------------------------------------------ 06_gap_measure
    mode2_dir = gap_dir / "mode_2"
    model_dir = gap_dir / "mode_model"
    gap_category = "gap"           # COCO category name of gap polygons
    gap_sections = 50              # cross-sections per annotation, shared by its arms (--n)
    # summary band + labels, shared by measure_img.py and measure_manual.py
    gap_summary_scale = 1.4        # summary band font × draw_scale
    gap_font_shrink = 0.9          # summary font shrink step until it fits the width
    gap_label_pad_px = 4           # white box padding around labels
    gap_band_pad_px = 20           # summary band padding
    gap_label_bg = (255, 255, 255)       # BGR; label boxes + summary band background
    gap_arm_colors = [             # BGR; one colour per arm centre line (cycled)
        (255, 128, 0), (0, 165, 255), (255, 0, 128), (0, 200, 120), (128, 0, 255),
    ]
    # ------------------------------------------------------------ 07_viewer (src/viewer, read-only results page)
    viewer_host = "127.0.0.1"      # localhost only; use "0.0.0.0" to open it on the phone (same Wi-Fi)
    viewer_port = 8000
