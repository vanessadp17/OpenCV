"""Generate an exact printable checkerboard PDF (vector, no rounding).

Calibration assumes a perfect grid, so that error went straight into the RMS.

Board: (checker_board_dim + 1) squares of Settings.checker_square_mm, e.g. 9 x 7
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from settings import Settings

PT_PER_MM = 72 / 25.4


def pt(mm: float) -> str:
    """mm -> PDF points, written with enough decimals that nothing is rounded away."""
    return f"{mm * PT_PER_MM:.4f}"


def board_content() -> tuple[str, float]:
    """PDF drawing operators for the board + ruler + text; returns (content, page height pt)."""
    S = Settings
    page_w, page_h = S.board_page_mm
    inner_cols, inner_rows = S.checker_board_dim
    cols, rows = inner_cols + 1, inner_rows + 1
    sq = S.checker_square_mm
    board_w, board_h = cols * sq, rows * sq
    x0, top = (page_w - board_w) / 2, (page_h - board_h) / 2   # board top-left, mm from page top-left
    font_mm = 9 / PT_PER_MM                                    # 9 pt text height in mm
    ruler_w = 3.0                                              # mm, tick length

    # everything must stay outside the quiet zone and inside the printable area
    side = x0 - S.board_quiet_mm - S.board_print_margin_mm      # free mm left / right
    band = top - S.board_quiet_mm - S.board_print_margin_mm     # free mm above / below
    if side < ruler_w + 5 or band < font_mm or S.board_ruler_mm > page_h - 2 * S.board_print_margin_mm:
        raise SystemExit("Board + quiet zone + ruler / text do not fit on the page, use smaller squares")

    def y_pdf(mm_from_top: float) -> float:                   # PDF y grows upward
        return page_h - mm_from_top

    ops = ["0 g"]                                              # black fill
    for r in range(rows):                                      # squares, top-left one black
        for c in range(cols):
            if (r + c) % 2 == 0:
                x, y = x0 + c * sq, y_pdf(top + (r + 1) * sq)
                ops.append(f"{pt(x)} {pt(y)} {pt(sq)} {pt(sq)} re f")

    # vertical ruler right of the board: 0.3 mm line with ticks every board_ruler_tick_mm
    rl = S.board_ruler_mm
    rx = x0 + board_w + S.board_quiet_mm + 2.0
    ry0 = y_pdf((page_h + rl) / 2)                             # bottom end, vertically centred
    ops.append(f"{pt(rx - 0.15)} {pt(ry0)} {pt(0.3)} {pt(rl)} re f")
    n_ticks = int(round(rl / S.board_ruler_tick_mm))
    for k in range(n_ticks + 1):
        ty = ry0 + k * S.board_ruler_tick_mm
        tick = ruler_w if k in (0, n_ticks) else ruler_w / 2
        ops.append(f"{pt(rx)} {pt(ty - 0.15)} {pt(tick)} {pt(0.3)} re f")

    # one text line above and one below the board
    text = [
        (S.board_print_margin_mm + font_mm,
         f"{cols} x {rows} squares of {sq:g} mm = {inner_cols} x {inner_rows} inner corners. "
         f"Print at 100 % / Actual size, glue flat on a rigid board, do not fold."),
        (page_h - S.board_print_margin_mm,
         f"Check with a ruler: right bar = {rl:g} mm, {inner_cols} squares = {inner_cols * sq:g} mm."),
    ]
    for mm_from_top, line in text:
        ops.append(f"BT /F1 9 Tf {pt(x0)} {pt(y_pdf(mm_from_top))} Td ({line}) Tj ET")
    return "\n".join(ops), page_h * PT_PER_MM


def write_pdf(path: Path) -> None:
    content, page_h_pt = board_content()
    page_w_pt = Settings.board_page_mm[0] * PT_PER_MM
    objs = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w_pt:.4f} {page_h_pt:.4f}] "
        "/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        f"<< /Length {len(content.encode())} >>\nstream\n{content}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(out)


if __name__ == "__main__":
    write_pdf(Settings.board_pdf_path)
    print(f"Saved {Settings.board_pdf_path}")
    print("Print at 100 % (Actual size), measure the ruler, glue it flat on something rigid.")
