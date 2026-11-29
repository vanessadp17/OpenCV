"""Generate an exact printable chessboard PDF (vector, no rounding).

Calibration assumes a perfect grid, so that error went straight into the RMS.

Board: (chessboard_dim + 1) squares of Settings.checker_square_mm, e.g. 9 x 7
squares of 25 mm -> 8 x 6 inner corners, centred on an A4 landscape page, with
a white quiet zone around it and a 100 mm ruler on the right to check the print scale.

Printing:
  - laser printer if possible, paper size A4, scale 100 % / "Actual size"
    (NOT "fit to page" / "shrink to fit")
  - measure the ruler (must be 100 mm) and 8 squares (must be 200 mm)
    -> if a square is not 25.0 mm, set Settings.checker_square_mm to the measured size
  - glue the whole sheet flat onto something rigid (foam board, clipboard, glass)
    with spray glue, no bubbles or waves; never fold it
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from viewer.sections.pdf import (A4_MM, FONT_MM, GAP_MM, PRINT_MARGIN_MM, RULER_MM, RULER_TICK_MM,
                                 TICK_MM, pt, text, vertical_ruler, write_pdf)
from viewer.sections.settings import Settings as S

PAGE_MM = A4_MM[::-1]   # A4 landscape (width, height)
QUIET_MM = 8.0          # white zone around the board, no ruler / text inside it


def board_content() -> str:
    """PDF drawing operators for the board + ruler + text."""
    page_w, page_h = PAGE_MM
    inner_cols, inner_rows = S.chessboard_dim
    cols, rows = inner_cols + 1, inner_rows + 1
    sq = S.checker_square_mm
    board_w, board_h = cols * sq, rows * sq
    x0, top = (page_w - board_w) / 2, (page_h - board_h) / 2   # board top-left, mm from page top-left

    # everything must stay outside the quiet zone and inside the printable area
    side = x0 - QUIET_MM - PRINT_MARGIN_MM      # free mm left / right
    band = top - QUIET_MM - PRINT_MARGIN_MM     # free mm above / below
    if side < TICK_MM + 5 or band < FONT_MM or RULER_MM > page_h - 2 * PRINT_MARGIN_MM:
        raise SystemExit("Board + quiet zone + ruler / text do not fit on the page, use smaller squares")

    def y_pdf(mm_from_top: float) -> float:                   # PDF y grows upward
        return page_h - mm_from_top

    ops = ["0 g"]                                              # black fill
    for r in range(rows):                                      # squares, top-left one black
        for c in range(cols):
            if (r + c) % 2 == 0:
                x, y = x0 + c * sq, y_pdf(top + (r + 1) * sq)
                ops.append(f"{pt(x)} {pt(y)} {pt(sq)} {pt(sq)} re f")

    # vertical ruler right of the board
    rl = RULER_MM
    rx = x0 + board_w + QUIET_MM + GAP_MM
    ry0 = y_pdf((page_h + rl) / 2)                             # bottom end, vertically centred
    ops += vertical_ruler(rx, ry0, rl, RULER_TICK_MM)

    # one text line above and one below the board
    lines = [
        (PRINT_MARGIN_MM + FONT_MM,
         f"{cols} x {rows} squares of {sq:g} mm = {inner_cols} x {inner_rows} inner corners. "
         f"Print at 100 % / Actual size, glue flat on a rigid board, do not fold."),
        (page_h - PRINT_MARGIN_MM,
         f"Check with a ruler: right bar = {rl:g} mm, {inner_cols} squares = {inner_cols * sq:g} mm."),
    ]
    for mm_from_top, line in lines:
        ops.append(text(x0, y_pdf(mm_from_top), line))
    return "\n".join(ops)


if __name__ == "__main__":
    write_pdf(S.board_pdf_path, board_content(), PAGE_MM)
    print(f"Saved {S.board_pdf_path}")
    print("Print at 100 % (Actual size), measure the ruler, glue it flat on something rigid.")
