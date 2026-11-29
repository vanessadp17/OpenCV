"""What the page shows. To add or change a section, edit SECTIONS only.

Each Section lists sources (see sources.py): Images (folder grid), File (one image / PDF),
GapResults (06_gap_measure image + JSON table), Calibration (.npz camera parameters).
All paths come from Settings, so the page follows wherever the scripts write.
"""
from dataclasses import dataclass, field

from viewer.sections.settings import Settings as S
from viewer.sources import Calibration, File, GapResults, Images, Source


@dataclass
class Section:
    id: str                                    # short id, used in the page anchor (#s-<id>)
    title: str
    run_hint: str                              # shown when a source is empty: how to produce it
    sources: list[Source] = field(default_factory=list)


SECTIONS = [
    Section("00", "Marker image", 'uv run "src/viewer/sections/00_marker_image/generate_marker.py" '
            '(printable PDF), uv run "src/viewer/sections/00_marker_image/main.py" (PNGs)', [
        File(label="Printable marker (print at 100 %)", path=S.marker_pdf_path),
        Images(label="ArUco markers", directory=S.markers_dir, collapsed=True),
    ]),
    Section("01", "Marker detection", 'uv run "src/viewer/sections/01_marker_detection/main_img.py"', [
        Images(label="Detected (yellow = valid, red = rejected)", directory=S.data_detected_dir),
        Images(label="Input images", directory=S.data_dir, collapsed=True),
    ]),
    Section("02", "Chessboard", 'uv run "src/viewer/sections/02_chessboard_image/generate_chessboard.py"', [
        File(label="Printable board (print at 100 %)", path=S.board_pdf_path),
    ]),
    Section("03", "Camera calibration", 'uv run "src/viewer/sections/03_camera_calibration/vet_iphone_images.py"', [
        File(label="iPhone coverage map", path=S.vet_map_path),
        Images(label="iPhone: accepted", directory=S.iphone_accepted_dir, collapsed=True),
        Images(label="iPhone: rejected", directory=S.iphone_rejected_dir, collapsed=True),
        Images(label="Webcam", directory=S.images_path / "webcam", collapsed=True),
    ]),
    Section("04", "Calibration data", 'uv run "src/viewer/sections/03_camera_calibration/calibration_script.py"', [
        Calibration(label="Saved calibrations", directory=S.calib_dir),
    ]),
    Section("05", "Marker distance", 'uv run "src/viewer/sections/05_marker_distance/distance_img.py"', [
        Images(label="Camera-to-marker distance", directory=S.dist_3d_dir),
    ]),
    Section("06", "Gap measure", 'uv run "src/viewer/sections/06_gap_measure/measure_img.py"', [
        GapResults(label="Model (COCO annotations)", directory=S.model_dir),
        GapResults(label="Manual (measure_manual.py)", directory=S.mode2_dir),
    ]),
]
