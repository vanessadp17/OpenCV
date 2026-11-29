from pathlib import Path

from cv2 import aruco
import cv2 as cv

# project root = src/; inputs/ and outputs/ sit next to it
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
    masks_dir = INPUTS / "aruco_masks" / "SegmentationClass"
    coco_dir = INPUTS / "annotations" / "instances_default.json"
    gap_dir = OUTPUTS / "aruco_gap_measure"
    img_exts = {".png", ".jpg", ".jpeg"}
    images_path = CAMERA_CALIBRATION / "images"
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

    # ------------------------------------------------------------ 00_marker_image
    marker_count = 20            # generates IDs 0 .. marker_count-1
    marker_image_px = 600        # side of the black marker in the PNG, in pixels
                                 # (image resolution only, NOT the printed size)
    marker_margin_cells = 6      # white quiet zone around the marker, in marker cells;
                                 # the detector needs it to find the black border
    markers_dir = MARKER_IMAGE / "markers"
    # Real edge length of the PRINTED black square, in mm (measure with a ruler,
    # white margin not included). generate_marker.py prints it at this size;
    # 05_marker_distance / 06_gap_measure use it for distance / pose / mm scale.
    marker_length_mm = 110.0
    # generate_marker.py: exact printable marker (A4 portrait)
    marker_pdf_id = 0                # marker ID to print (--id N overrides)
    marker_page_mm = (210.0, 297.0)  # A4 portrait (width, height)
    marker_quiet_cells = 1           # white zone around the black square, in marker cells
                                     # (ArUco needs >= 1; no ruler / text inside it)
    marker_ruler_mm = 100.0          # scale-check bar, printed vertically right of the marker
    marker_ruler_tick_mm = 10.0      # tick spacing on that bar
    marker_print_margin_mm = 5.0     # keep content this far from the paper edge (printer limit)
    marker_pdf_name = "Marker-A4-{mm:g}mm-id{id}.pdf"     # {mm}, {id} filled in per marker
    marker_pdf_path = MARKER_IMAGE / marker_pdf_name.format(mm=marker_length_mm, id=marker_pdf_id)
    # ------------------------------------------------------------ 01_marker_detection
    yellow = (0, 255, 255)      # yellow = valid detection
    red = (0, 0, 255)           # red = rejected by the checks
    blue = (200, 100, 0)        # label text of a valid detection (BGR)
    # ------------------------------------------------------------ 03_camera_calibration
    chessboard_dim = (8, 6)
    checker_square_mm = 25
    termination_criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    calib_device = "iphone"
    calib_data = f"MultiMatrix_{calib_device}"
    calib_dir = CALIB_DATA
    green = (0, 255, 0)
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
    lens_shift_samples = 50          # points per image edge when measuring distortion shift
    lens_shift_negligible_px = 0.5   # px at calib_ref_width; max undistortion shift below this -> lens correction not needed

    # calibrate.find_board(): chessboard detection + corner refinement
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

    # calibration_script.py: portrait vs landscape check. With enough shots of each, both
    # subsets are calibrated alone, then: does each group's K, D fit the OTHER group's photos
    # (cross-fit), and how much does the combined calibration change the board distance vs a
    # group's own (effect)? OpenCV's sigma assumes a perfect model and overstates differences,
    # so it is printed for information only (docs/research/combined-iphone-calibration.md)
    calib_orient_min_images = 8      # images needed in each orientation group for the check
    calib_orient_crossfit_px = 0.05  # px at calib_ref_width; max extra median per-image RMS when a
                                     # group's photos are fitted with the other group's K, D
                                     # (current data 0.01-0.03, old low-tilt data ~0.07). Absolute,
                                     # not a ratio: a very low own RMS makes any ratio look large
    calib_orient_dist_pct = 0.5      # %; max median |distance change| combined vs own calibration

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
    vet_min_per_orientation = 6      # accepted shots wanted held portrait AND landscape
    vet_map_max_side = 1000          # px; longest side of the saved coverage map
    vet_map_path = OUTPUTS / "calib_coverage_iphone.png"
    vet_map_alpha = 0.35             # opacity of the red fill on uncovered regions
    # pdf.py: printable targets (00 marker, 02 chessboard)
    pdf_font_pt = 9                  # text size
    pdf_line_mm = 0.3                # ruler bar / tick thickness
    pdf_tick_mm = 3.0                # length of a ruler end tick (others are half)
    pdf_gap_mm = 2.0                 # ruler / text sit this far outside the quiet zone
    pdf_line_spacing = 1.4           # baseline-to-baseline distance, in text heights
    # 02_chessboard_image/generate_chessboard.py: exact printable target (A4 landscape)
    board_pdf_path = CHESSBOARD_IMAGE / "Chessboard-A4-25mm-8x6.pdf"
    board_page_mm = (297.0, 210.0)   # A4 landscape (width, height)
    board_ruler_mm = 100.0           # scale-check bar, printed vertically right of the board
    board_ruler_tick_mm = 10.0       # tick spacing on that bar
    board_quiet_mm = 8.0             # white zone around the board, no ruler / text inside it
    board_print_margin_mm = 5.0      # keep content this far from the paper edge (printer limit)
    # ------------------------------------------------------------ 05_marker_distance
    # uses marker_length_mm (00_marker_image)
    # ------------------------------------------------------------ 06_gap_measure
    mode2_dir = gap_dir / "mode_2"
    model_dir = gap_dir / "mode_model"
    draw_ref_width = 1000           # px; image width at which drawing scale = 1 (draw_scale)

    # measure_img.py: COCO input
    gap_category = "gap"           # COCO category name of gap polygons
    gap_sections = 50              # cross-sections per annotation, shared by its arms (--n)

    # gap_shape.py: mask used to find arms / junctions (widths come from the exact polygon
    # in image px; only each section's two end points are mapped to mm)
    gap_mask_px_per_width = 12     # mask px across the gap (sets the image px -> mask px scale)
    gap_mask_res_min = 0.25        # mask px per image px, lower clamp of that scale
    gap_mask_res_max = 4.0         # mask px per image px, upper clamp (upsamples thin gaps)
    gap_mask_max_side = 4000       # px; mask side cap (float distance transform <= 64 MB)
    gap_mask_min_width_px = 4      # px; warn when the gap is thinner than this in the mask
    gap_mask_margin_px = 4         # px; empty border around the polygon in the mask
    gap_mask_subpixel_bits = 4     # fillPoly sub-pixel precision (vertices at 1/16 px)
    gap_thinning = cv.ximgproc.THINNING_GUOHALL   # centre-line algorithm (Zhang-Suen
                                   # erases anti-diagonal arms, e.g. one stroke of an X)
    gap_resample_per_width = 4     # centre-line points per gap width
    gap_smooth_window = 1.0        # × gap width; centre-line smoothing half-window
    gap_recentre_iters = 2         # passes moving the centre line midway between the polygon edges
    gap_recentre_smooth = 0.5      # × gap width; smoothing half-window after each re-centre pass

    # gap_shape.py: arms, corners, junctions (lengths are in multiples of the gap width)
    gap_spur_factor = 1.5          # open branch shorter than this × width = thinning artefact
    gap_corner_window = 3.0        # × width; direction window before/after a point (corners, tangents)
    gap_corner_deg = 35.0          # deg; turn sharper than this splits an arm (L corner)
    gap_straight_deg = 20.0        # deg; max deviation for two arms to continue through a junction
    gap_axis_deg = 15.0            # deg; within this of image axes = horizontal / vertical / "+"
    gap_curved_deg = 20.0          # deg; total turning above this = "curved" arm
    gap_junction_pad = 1.0         # × width added to the junction radius (no sections inside)
    gap_end_pad = 0.5              # × width kept free at open arm ends
    gap_max_width_ratio = 2.0      # drop a section wider than this × local mask width

    # measure_img.py: drawing
    gap_overlay_alpha = 0.3        # polygon overlay opacity
    gap_label_scale = 1.1          # section label font × draw_scale
    gap_tag_scale = 1.2            # arm tag / junction type font × draw_scale
    gap_summary_scale = 1.4        # summary band font × draw_scale
    gap_font_shrink = 0.9          # summary font shrink step until it fits the width
    gap_label_offset = 8           # × line thickness; label distance from its point
    gap_label_pad_px = 4           # white box padding around labels
    gap_band_pad_px = 20           # summary band padding
    gap_band_line_gap = 0.5        # × text height; space between header lines (summary + one per arm)
    gap_centre_line_px = 1         # × line thickness; arm centre-line thickness
    gap_point_radius = 1           # × line thickness; section end-point radius
    gap_label_bg = (255, 255, 255)       # BGR; label boxes + summary band background
    gap_junction_color = (255, 0, 255)   # BGR; junction circles + type
    gap_arm_colors = [             # BGR; one colour per arm centre line (cycled)
        (255, 128, 0), (0, 165, 255), (255, 0, 128), (0, 200, 120), (128, 0, 255),
    ]

    # measure_manual.py: point picker window (sizes in screen px; zoom is relative)
    manual_display_max = 1280      # px; longest window side at zoom x1
    manual_max_zoom = 40.0         # highest zoom factor
    manual_zoom_step = 1.25        # zoom factor per wheel notch / "+" (zoom out = 1 / step)
    manual_nearest_zoom = 2.0      # screen px per image px above which pixels are drawn as blocks
    manual_pan_fraction = 0.125    # wasd pan step, fraction of the window width
    manual_wait_ms = 20            # ms; event-loop poll interval (cv.waitKey)
    manual_marker_radius = 6       # px; circle around a clicked point
    manual_marker_cross = 10       # px; cross size at a clicked point
    manual_line_px = 1             # px; line / marker / text thickness in the window
    manual_tag_scale = 1.0         # font scale of the live "#k x.x mm" tags
    manual_tag_offset = 10         # px; tag distance right of the line
    manual_tag_pad = 2             # px; white box padding around a tag
    manual_hint_height = 22        # px; white hint bar at the top of the window
    manual_hint_org = (6, 16)      # px; text position inside the hint bar
    manual_hint_scale = 1.0        # font scale of the hint text
    # keys (cv.waitKey codes): Enter/Space confirm, q/Esc cancel, u/Backspace undo
    # (Backspace is 8, or 127 on macOS)
    manual_keys_confirm = (13, 32)
    manual_keys_cancel = (ord("q"), 27)
    manual_keys_undo = (ord("u"), 8, 127)

    # measure_manual.py: saved annotation (summary band reuses gap_summary_scale,
    # gap_font_shrink, gap_band_pad_px and gap_label_bg)
    manual_label_scale = 1.5       # "#k x.x mm" font × draw_scale
    manual_label_offset = 12       # × line thickness; label distance above / below the line
    manual_label_step_pad = 10     # px; extra space between stacked label positions
    manual_label_tries = 15        # positions tried on each side before giving up
    # ------------------------------------------------------------ 7. viewer (src/viewer, read-only results page)
    viewer_host = "127.0.0.1"      # localhost only; use "0.0.0.0" to open it on the phone (same Wi-Fi)
    viewer_port = 8000
    viewer_thumb_px = 480          # px; longest side of grid thumbnails (full image opens on click)
    viewer_thumb_quality = 80      # JPEG quality of thumbnails
    viewer_thumb_cache = 512       # thumbnails kept in memory (keyed on file + modification time)
