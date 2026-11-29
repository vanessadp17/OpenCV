"""Minimal one-page vector PDF writer for exact printable targets.

Used by 00_marker_image/generate_marker.py and 02_chessboard_image/generate_chessboard.py.
Coordinates are mm from the page's bottom-left corner (PDF y grows upward); pt() writes
them as PDF points with enough decimals that nothing is rounded away.
"""
from pathlib import Path

PT_PER_MM = 72 / 25.4
A4_MM = (210.0, 297.0)          # A4 portrait (width, height); landscape = A4_MM[::-1]
PRINT_MARGIN_MM = 5.0           # keep content this far from the paper edge (printer limit)
FONT_PT = 9                     # text size
FONT_MM = FONT_PT / PT_PER_MM   # text height in mm
LINE_SPACING = 1.4              # baseline-to-baseline distance, in text heights
LINE_MM = 0.3                   # ruler bar / tick thickness
TICK_MM = 3.0                   # length of a ruler end tick (others are half)
RULER_MM = 100.0                # scale-check bar printed beside the target
RULER_TICK_MM = 10.0            # tick spacing on that bar
GAP_MM = 2.0                    # ruler / text sit this far outside the quiet zone


def pt(mm: float) -> str:
    """mm -> PDF points, written with enough decimals that nothing is rounded away."""
    return f"{mm * PT_PER_MM:.4f}"


def vertical_ruler(x: float, y_bottom: float, length: float, tick_step: float) -> list[str]:
    """Scale-check bar at x (mm), from y_bottom (mm) upward, with a tick every tick_step mm
    pointing right; end ticks are full length, the others half."""
    line = LINE_MM
    ops = [f"{pt(x - line / 2)} {pt(y_bottom)} {pt(line)} {pt(length)} re f"]
    n_ticks = int(round(length / tick_step))
    for k in range(n_ticks + 1):
        ty = y_bottom + k * tick_step
        tick = TICK_MM if k in (0, n_ticks) else TICK_MM / 2
        ops.append(f"{pt(x)} {pt(ty - line / 2)} {pt(tick)} {pt(line)} re f")
    return ops


def text(x: float, y: float, line: str) -> str:
    """One line of Helvetica at FONT_PT, baseline-left at (x, y) mm."""
    line = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return f"BT /F1 {FONT_PT:g} Tf {pt(x)} {pt(y)} Td ({line}) Tj ET"


def write_pdf(path: Path, content: str, page_mm: tuple[float, float]) -> None:
    """Write a one-page PDF of size page_mm (width, height) with the given drawing operators."""
    page_w_pt, page_h_pt = page_mm[0] * PT_PER_MM, page_mm[1] * PT_PER_MM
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out)
