import json
import sys
from pathlib import Path
from typing import Callable

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from viewer.sections.calibrate import calibrated_region, calibration_for_image
from viewer.sections.geometry import draw_scale, lens_ok, marker_homography, plane_mm
from viewer.sections.settings import Settings as S

WINDOW = "mode_2: pick point pairs"

# point picker window (sizes in screen px; zoom is relative)
ZOOM_STEP = 1.25    # zoom factor per wheel notch / "+" (zoom out = 1 / step)
LINE_PX = 1         # px; line / marker / text thickness in the window
TAG_SCALE = 1.0     # font scale of the live "#k x.x mm" tags
# keys (cv.waitKey codes): Enter/Space confirm, q/Esc cancel, u/Backspace undo
# (Backspace is 8, or 127 on macOS)
KEYS_CONFIRM = (13, 32)
KEYS_CANCEL = (ord("q"), 27)
KEYS_UNDO = (ord("u"), 8, 127)

# saved annotation
LABEL_OFFSET = 4    # × line thickness; label distance beside the line end

Point = tuple[float, float]
Pair = tuple[Point, Point]


# ------------------------------------------------------------------ helpers
def pick_point_pairs(
    frame: np.ndarray,
    measure: Callable[[Point, Point], float] | None = None,
    display_max: int = 1280,  # px; longest window side at zoom x1
) -> list[Pair] | None:
    """Let the user click any number of two-point lines on the image, with zoom and pan.

    Left click        add point; every 2 clicks make one line
    u / Backspace     undo last point
    r                 clear all points
    mouse wheel / + - zoom in / out around the cursor
    right-drag / wasd pan
    0                 reset zoom
    Enter / Space     confirm (needs >= 1 complete line; an unpaired last point is dropped)
    q / Esc           cancel

    measure: optional (p1, p2) -> mm, shown live next to each line.
    Returns the lines as [(p1, p2), ...] in image pixel coordinates (sub-pixel when
    zoomed), or None if cancelled.
    """
    H, W = frame.shape[:2]
    fit = min(display_max / max(W, H), 1.0)            # whole image fits on screen at zoom 1
    disp_w, disp_h = int(W * fit), int(H * fit)
    max_zoom = 40.0  # highest zoom factor

    points: list[Point] = []                           # flat; pairs are (0,1), (2,3), ...
    mm_cache: list[float] = []                         # live measurement per complete pair
    view = {"zoom": 1.0, "x0": 0.0, "y0": 0.0}         # top-left of the crop, image px
    mouse = {"x": disp_w // 2, "y": disp_h // 2, "drag": None}

    def pairs() -> list[Pair]:
        return [(points[i], points[i + 1]) for i in range(0, len(points) - 1, 2)]

    def crop_size() -> tuple[float, float]:
        return W / view["zoom"], H / view["zoom"]

    def clamp() -> None:
        cw, ch = crop_size()
        view["x0"] = float(np.clip(view["x0"], 0, W - cw))
        view["y0"] = float(np.clip(view["y0"], 0, H - ch))

    def to_image(x: float, y: float) -> Point:
        cw, ch = crop_size()
        return view["x0"] + x * cw / disp_w, view["y0"] + y * ch / disp_h

    def to_display(p: Point) -> tuple[int, int]:
        cw, ch = crop_size()
        return (int(round((p[0] - view["x0"]) * disp_w / cw)),
                int(round((p[1] - view["y0"]) * disp_h / ch)))

    def zoom_at(factor: float, x: float, y: float) -> None:
        """Zoom keeping the image point under (x, y) fixed on screen."""
        ix, iy = to_image(x, y)
        view["zoom"] = float(np.clip(view["zoom"] * factor, 1.0, max_zoom))
        cw, ch = crop_size()
        view["x0"] = ix - x * cw / disp_w
        view["y0"] = iy - y * ch / disp_h
        clamp()

    def pan(dx_disp: float, dy_disp: float) -> None:
        cw, ch = crop_size()
        view["x0"] -= dx_disp * cw / disp_w
        view["y0"] -= dy_disp * ch / disp_h
        clamp()

    def on_mouse(event, x, y, flags, _param):
        mouse["x"], mouse["y"] = x, y
        if event == cv.EVENT_LBUTTONDOWN:
            points.append(to_image(x + 0.5, y + 0.5))   # centre of the clicked screen pixel
        elif event == cv.EVENT_MOUSEWHEEL:
            # some cv2 builds lack getMouseWheelDelta; the delta is the high 16 bits
            # of flags, so its sign is the sign of flags (> 0 = wheel up)
            delta = cv.getMouseWheelDelta(flags) if hasattr(cv, "getMouseWheelDelta") else flags
            zoom_at(ZOOM_STEP if delta > 0 else 1.0 / ZOOM_STEP,
                    x, y)
        elif event == cv.EVENT_RBUTTONDOWN:
            mouse["drag"] = (x, y)
        elif event == cv.EVENT_MOUSEMOVE and mouse["drag"] is not None:
            pan(x - mouse["drag"][0], y - mouse["drag"][1])
            mouse["drag"] = (x, y)
        elif event == cv.EVENT_RBUTTONUP:
            mouse["drag"] = None

    cv.namedWindow(WINDOW, cv.WINDOW_AUTOSIZE)       # 1 screen px = 1 display px
    cv.setMouseCallback(WINDOW, on_mouse)
    try:
        while True:
            cw, ch = crop_size()
            x0, y0 = int(view["x0"]), int(view["y0"])
            x1 = min(int(np.ceil(view["x0"] + cw)), W)
            y1 = min(int(np.ceil(view["y0"] + ch)), H)
            # warpAffine keeps the sub-pixel offset, so clicks map back exactly
            M = np.float32([[disp_w / cw, 0, -(view["x0"] - x0) * disp_w / cw],
                            [0, disp_h / ch, -(view["y0"] - y0) * disp_h / ch]])
            # above 2.0 screen px per image px, draw pixels as blocks
            interp = (cv.INTER_NEAREST if view["zoom"] * fit > 2.0
                      else cv.INTER_AREA)
            canvas = cv.warpAffine(frame[y0:y1, x0:x1], M, (disp_w, disp_h), flags=interp)

            # keep live measurements in step with the complete pairs (points only
            # change by adding at / removing from the end)
            current = pairs()
            del mm_cache[len(current):]
            if measure is not None:
                for p1, p2 in current[len(mm_cache):]:
                    mm_cache.append(measure(p1, p2))

            # markers drawn in display space: constant size at any zoom
            for k, (p1, p2) in enumerate(current):
                a, b = to_display(p1), to_display(p2)
                cv.line(canvas, a, b, S.yellow, LINE_PX, S.line)
                tag = f"#{k + 1}" + (f" {mm_cache[k]:.1f} mm" if measure is not None else "")
                (tw, th), base = cv.getTextSize(tag, S.font, TAG_SCALE, LINE_PX)
                org = (max(a, b)[0] + 10, (a[1] + b[1]) // 2 + th // 2)  # tag 10 px right of the line
                pad = 2  # px; white box padding around a tag
                cv.rectangle(canvas, (org[0] - pad, org[1] - th - pad),
                             (org[0] + tw + pad, org[1] + base + pad), S.gap_label_bg, -1)
                cv.putText(canvas, tag, org, S.font, TAG_SCALE, S.blue,
                           LINE_PX, S.line)
            for p in points:
                d = to_display(p)
                cv.circle(canvas, d, 6, S.red, LINE_PX, S.line)  # 6 px circle radius
                cv.drawMarker(canvas, d, S.red, cv.MARKER_CROSS, 10,  # 10 px cross size
                              LINE_PX)

            hint = (f"zoom x{view['zoom']:.1f} | {len(current)} lines | click pairs "
                    "u=undo r=reset wheel/+-=zoom right-drag/wasd=pan 0=fit Enter=ok q=cancel")
            cv.rectangle(canvas, (0, 0), (disp_w, 22), S.gap_label_bg, -1)  # 22 px hint bar
            # text at (6, 16) px inside the bar, font scale 1.0
            cv.putText(canvas, hint, (6, 16), S.font, 1.0, S.red,
                       LINE_PX, S.line)
            cv.imshow(WINDOW, canvas)

            key = cv.waitKey(20) & 0xFF  # 20 ms event-loop poll interval
            if key in KEYS_CONFIRM and current:  # Enter / Space
                if len(points) % 2:
                    print("unpaired last point dropped")
                return current
            if key in KEYS_CANCEL:               # q / Esc
                return None
            if key in KEYS_UNDO:                 # u / Backspace
                if points:
                    points.pop()
            elif key == ord("r"):
                points.clear()
            elif key in (ord("+"), ord("=")):
                zoom_at(ZOOM_STEP, mouse["x"], mouse["y"])
            elif key in (ord("-"), ord("_")):
                zoom_at(1.0 / ZOOM_STEP, mouse["x"], mouse["y"])
            elif key == ord("0"):
                view.update(zoom=1.0, x0=0.0, y0=0.0)
            elif key in (ord("w"), ord("a"), ord("s"), ord("d")):
                step = int(disp_w * 0.125)  # pan step: 1/8 of the window width
                dx = {ord("a"): step, ord("d"): -step}.get(key, 0)
                dy = {ord("w"): step, ord("s"): -step}.get(key, 0)
                pan(dx, dy)
    finally:
        cv.destroyWindow(WINDOW)


def annotate_gaps(
    frame: np.ndarray, pairs: list[Pair], gaps_mm: list[float], marker: np.ndarray | None = None
) -> np.ndarray:
    """Draw every line (two points + joining line) with its "#k x.x mm" label.

    Labels go beside the line, past its right end (left end if no room), so they do
    not cover the gap; they move up / down when they would overlap a label already drawn. With more than one line, a min/mean/max
    summary is added in a white band ABOVE the photo (image y shifts by its height).
    """
    out = frame.copy()
    scale, thickness = draw_scale(out)
    h, w = out.shape[:2]
    font_scale = 0.8 * scale  # "#k x.x mm" label font × draw_scale
    text_px = max(thickness // 2, 1)  # thinner strokes for the small label
    pad = S.gap_label_pad_px

    if marker is not None:
        cv.polylines(out, [marker.astype(np.int32)], True, S.green, thickness, S.line)
    int_pairs = [(tuple(map(int, p1)), tuple(map(int, p2))) for p1, p2 in pairs]
    for p1, p2 in int_pairs:
        cv.line(out, p1, p2, S.yellow, thickness, S.line)
        for p in (p1, p2):
            cv.circle(out, p, thickness, S.red, -1, S.line)

    placed: list[tuple[int, int, int, int]] = []
    for k, ((p1, p2), gap) in enumerate(zip(int_pairs, gaps_mm)):
        label = f"#{k + 1} {gap:.1f} mm"
        (tw, th), base = cv.getTextSize(label, S.font, font_scale, text_px)
        left, right = sorted((p1, p2))
        x = right[0] + LABEL_OFFSET * thickness + pad
        if x + tw + pad > w:                       # no room on the right: go left
            x = left[0] - LABEL_OFFSET * thickness - pad - tw
        x = int(np.clip(x, pad, w - tw - pad))
        beside = (p1[1] + p2[1]) // 2 + (th - base) // 2   # centred on the line
        step = th + base + 2 * pad + 2  # 2 px extra between stacked label positions
        # try beside the line, then further up / down until a free spot is found
        candidates = [beside]
        for i in range(1, 15):  # 15 positions tried per side before giving up
            candidates += [beside - i * step, beside + i * step]
        valid = [y for y in candidates if th + pad <= y <= h - base - pad]

        def box(y):
            return x - pad, y - th - pad, x + tw + pad, y + base + pad

        def free(b):
            return not any(b[0] < q[2] and q[0] < b[2] and b[1] < q[3] and q[1] < b[3]
                           for q in placed)

        y = next((y for y in valid if free(box(y))),
                 valid[0] if valid else int(np.clip(beside, th + pad, h - base - pad)))
        b = box(y)
        placed.append(b)
        # white box behind the text so it is readable on any background
        cv.rectangle(out, b[:2], b[2:], S.gap_label_bg, -1)
        cv.putText(out, label, (x, y), S.font, font_scale, S.blue, text_px, S.line)

    if len(gaps_mm) > 1:
        g = np.array(gaps_mm)
        text = f"n={len(g)} | min {g.min():.1f} / mean {g.mean():.1f} / max {g.max():.1f} mm"
        s = S.gap_summary_scale * scale
        while cv.getTextSize(text, S.font, s, thickness)[0][0] > w - S.gap_band_pad_px:
            s *= S.gap_font_shrink                         # shrink to fit narrow images
        (_, th), base = cv.getTextSize(text, S.font, s, thickness)
        band = th + base + S.gap_band_pad_px
        half = S.gap_band_pad_px // 2
        out = cv.copyMakeBorder(out, band, 0, 0, 0, cv.BORDER_CONSTANT, value=S.gap_label_bg)
        cv.putText(out, text, (half, half + th), S.font, s, S.red, thickness, S.line)
    return out


# ------------------------------------------------------------------ mode 2
def mode_2(
    image_path: Path | str,
    pairs: list[Pair] | None = None,
    out_dir: Path = S.mode2_dir,
    show: bool = False,
) -> list[float] | None:
    """Measure the gap along any number of two-point lines on an image, in mm.

    1. calibrate on the ArUco marker (scale + perspective of the marker plane)
    2. take the lines (clicked by the user unless `pairs` is given)
    3. annotate each line's points, joining line and label; save image + JSON to out_dir
    4. return one gap in mm per line (None if no valid marker or picking was cancelled)

    The points must lie on (roughly) the same plane as the marker.
    """
    image_path = Path(image_path)
    frame = cv.imread(str(image_path), cv.IMREAD_COLOR)
    if frame is None:
        print(f"{image_path.name}: could not read")
        return None
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    # K, D rotated to this photo's orientation (portrait / landscape).
    # Lens correction from another camera/resolution moves points to wrong places
    # (e.g. a 3024x4032 phone photo gave 178 mm instead of ~2.7 mm). Without it,
    # the marker homography still corrects scale and perspective.
    img_size = (frame.shape[1], frame.shape[0])
    cam_mat, dist_coef, lens_correction = calibration_for_image(image_path, img_size)
    if not lens_correction:
        calib_w, calib_h = S.calib_image_size
        print(f"{image_path.name}: {img_size[0]}x{img_size[1]} != calibration "
              f"{calib_w}x{calib_h} in any orientation, lens correction skipped")
        dist_coef = np.zeros_like(dist_coef)   # undistortPoints becomes a no-op
    calib = marker_homography(gray, cam_mat, dist_coef)
    if calib is None:
        print(f"{image_path.name}: no valid ArUco marker, cannot calibrate")
        return None
    H, marker = calib

    def to_mm(line_pairs: list[Pair]) -> list[float]:
        """Gap in mm for each (p1, p2): undistort, map to the marker plane, measure."""
        flat = np.float32([p for pair in line_pairs for p in pair])
        plane = plane_mm(flat, cam_mat, dist_coef, H).reshape(-1, 2, 2)
        return [float(d) for d in np.linalg.norm(plane[:, 0] - plane[:, 1], axis=1)]

    if pairs is None:
        pairs = pick_point_pairs(frame, measure=lambda p1, p2: to_mm([(p1, p2)])[0])
        if pairs is None:
            print(f"{image_path.name}: cancelled")
            return None
    if not pairs:
        print(f"{image_path.name}: no lines")
        return None

    gaps_mm = to_mm(pairs)
    # lines with an end-point where the lens model is extrapolated (outside the calibrated
    # region, or the undistortion doesn't round-trip): the mm value can be badly wrong
    hull = calibrated_region(image_path, img_size) if lens_correction else None
    outside = [bool(lens_correction and not lens_ok(np.float64(pair), cam_mat, dist_coef, hull).all())
               for pair in pairs]
    for k, (gap, bad) in enumerate(zip(gaps_mm, outside), 1):
        print(f"{image_path.name}: line #{k} gap {gap:.1f} mm"
              + ("  WARNING: outside the calibrated lens region, may be wrong" if bad else ""))
    g = np.array(gaps_mm)
    summary = {"min": round(float(g.min()), S.out_decimals), "mean": round(float(g.mean()), S.out_decimals),
               "max": round(float(g.max()), S.out_decimals)}
    if len(gaps_mm) > 1:
        print(f"{image_path.name}: n={len(g)} min {summary['min']:.1f} / "
              f"mean {summary['mean']:.1f} / max {summary['max']:.1f} mm")

    annotated = annotate_gaps(frame, pairs, gaps_mm, marker)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv.imwrite(str(out_dir / f"{image_path.stem}_gaps{image_path.suffix}"), annotated)
    (out_dir / f"{image_path.stem}_gaps.json").write_text(json.dumps({
        "image": image_path.name,
        "marker_corners_px": marker.tolist(),
        "lens_correction": lens_correction,
        "marker_length_mm": S.marker_length_mm,
        # *_px coordinates are in the ORIGINAL image; in the saved _gaps image add
        # this many pixels to y (white summary band on top, only with > 1 line)
        "summary_band_px": annotated.shape[0] - frame.shape[0],
        "lines": [{"id": k, "p1_px": list(map(float, p1)), "p2_px": list(map(float, p2)),
                   "gap_mm": round(gap, S.out_decimals), "outside_calibration": bad}
                  for k, ((p1, p2), gap, bad) in enumerate(zip(pairs, gaps_mm, outside), 1)],
        "gap_mm": summary,
    }, indent=2))

    if show:
        cv.namedWindow("mode_2: result", cv.WINDOW_NORMAL)
        cv.imshow("mode_2: result", annotated)
        cv.waitKey(0)
        cv.destroyWindow("mode_2: result")
    return gaps_mm


if __name__ == "__main__":
    # python measure_manual.py [image ...] [--show]   (default: every image in S.data_dir)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    paths = [Path(a) for a in args] or sorted(
        p for p in S.data_dir.iterdir() if p.suffix.lower() in S.img_exts
    )
    for path in paths:
        mode_2(path, show="--show" in sys.argv)
