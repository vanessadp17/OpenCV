"""Generate an exact printable ArUco marker PDF (vector, no rounding).

Distance and gap measurements scale with the marker's real size, so a print that is off
by 1 % puts a 1 % error on every mm result.

Marker: ID Settings.marker_pdf_id (or --id N) of Settings.aruco_dict, black square of
Settings.marker_length_mm (110 mm), centred on an A4 portrait page, with a white quiet
zone of one marker cell around it and a 100 mm ruler on the right to
check the print scale. Each cell is drawn as an exact vector square, all in one fill, so
neighbouring cells meet without hairline seams.

Printing:
  - laser printer if possible, paper size A4, scale 100 % / "Actual size"
    (NOT "fit to page" / "shrink to fit")
  - measure the ruler (must be 100 mm) and the black square (must be 110 mm)
    -> if the square is not 110.0 mm, set Settings.marker_length_mm to the measured size
  - glue the whole sheet flat onto something rigid (foam board, clipboard, glass)
    with spray glue, no bubbles or waves; never fold it; don't trim the white border

    python generate_marker.py [--id N]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from cv2 import aruco

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from viewer.sections.pdf import (A4_MM, FONT_MM, GAP_MM, LINE_SPACING, PRINT_MARGIN_MM, RULER_MM,
                                 RULER_TICK_MM, TICK_MM, pt, text, vertical_ruler, write_pdf)
from viewer.sections.settings import MARKER_IMAGE, Settings as S


def dict_name(dict_id: int) -> str:
    """aruco.DICT_4X4_50 (an int) -> "DICT_4X4_50"."""
    return next(n for n in dir(aruco) if n.startswith("DICT_") and getattr(aruco, n) == dict_id)


def marker_cells(marker_id: int) -> np.ndarray:
    """(n, n) bool grid, True = black, top row first; n = marker bits + 2 border cells."""
    dictionary = aruco.getPredefinedDictionary(S.aruco_dict)
    if not 0 <= marker_id < len(dictionary.bytesList):
        raise SystemExit(f"--id must be 0..{len(dictionary.bytesList) - 1} for {dict_name(S.aruco_dict)}")
    n = dictionary.markerSize + 2
    return aruco.generateImageMarker(dictionary, marker_id, n) == 0   # 1 px per cell


def marker_content(marker_id: int) -> str:
    """PDF drawing operators for the marker + ruler + text."""
    page_w, page_h = A4_MM                                     # A4 portrait
    cells = marker_cells(marker_id)
    side = S.marker_length_mm
    cell = side / cells.shape[0]
    quiet = cell                                               # white quiet zone: 1 cell (ArUco needs >= 1)
    x0, top = (page_w - side) / 2, (page_h - side) / 2         # marker top-left, mm from page top-left
    margin = PRINT_MARGIN_MM
    step = LINE_SPACING * FONT_MM                         # baseline to baseline

    def y_pdf(mm_from_top: float) -> float:                    # PDF y grows upward
        return page_h - mm_from_top

    rl = RULER_MM
    rx = x0 + side + quiet + GAP_MM
    above = [f"ArUco {dict_name(S.aruco_dict)}, ID {marker_id}: black square = {side:g} mm.",
             "Print at 100 % / Actual size, glue flat on a rigid board, do not fold or trim."]
    below = [f"Check with a ruler: right bar = {rl:g} mm, black square = {side:g} mm."]

    # everything must stay outside the quiet zone and inside the printable area
    text_top = top - quiet - GAP_MM - (len(above) - 1) * step - FONT_MM
    text_bottom = top + side + quiet + GAP_MM + len(below) * step
    if (rx + TICK_MM > page_w - margin or text_top < margin or text_bottom > page_h - margin
            or rl > page_h - 2 * margin):
        raise SystemExit("Marker + quiet zone + ruler / text do not fit on the page, use a smaller marker")

    # black cells as one path, filled once: no seams where neighbouring cells meet
    squares = [f"{pt(x0 + c * cell)} {pt(y_pdf(top + (r + 1) * cell))} {pt(cell)} {pt(cell)} re"
               for r, c in np.argwhere(cells)]
    ops = ["0 g", "\n".join(squares) + " f"]

    # vertical ruler right of the marker, vertically centred
    ops += vertical_ruler(rx, y_pdf((page_h + rl) / 2), rl, RULER_TICK_MM)

    # text: lines above the quiet zone (last line closest to it), lines below it
    for i, line in enumerate(reversed(above)):
        ops.append(text(x0, y_pdf(top - quiet - GAP_MM - i * step), line))
    for i, line in enumerate(below, 1):
        ops.append(text(x0, y_pdf(top + side + quiet + GAP_MM + i * step), line))
    return "\n".join(ops)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--id", type=int, default=S.marker_pdf_id, help="marker ID to print")
    marker_id = ap.parse_args().id
    path = MARKER_IMAGE / S.marker_pdf_name.format(mm=S.marker_length_mm, id=marker_id)
    write_pdf(path, marker_content(marker_id), A4_MM)
    print(f"Saved {path}")
    print(f"Print at 100 % (Actual size), check the ruler and the {S.marker_length_mm:g} mm square, "
          "glue it flat on something rigid.")
