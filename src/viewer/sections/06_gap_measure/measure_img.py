"""Measure the gap width along COCO "gap" polygon annotations, in mm.

For every annotated image:
1. calibrate on the ArUco marker: a homography maps image pixels to mm on the
   marker plane (plus lens correction when the image matches the calibration size)
2. group the image's gap polygons into networks (polygons that overlap or touch are one
   network) and split each network into arms and junctions (gap_shape.analyse_gap):
   straight, diagonal, curved, L, T, H, +, X shapes; arms continuing in the same
   direction through a junction are one arm, even when offset
3. per arm: sections = two points on the network's outer edges, perpendicular to the
   edges on the marker plane, right up to every junction mouth; the line between them
   mapped to mm exactly like the manual two-point tool; end-to-end length; per-side stats
4. draw the overlay, centre lines, sections and junctions; the summary and one line
   per arm go in a header band, each arm line in its centre-line colour (no A1/A2 tag
   on the image); save the image + JSON to Settings.model_dir and return the widths in mm

The gap must lie on (roughly) the same plane as the marker.

    python measure_img.py [--show] [--n N]   (N default: Settings.gap_sections)
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]   # src/
sys.path[:0] = [str(REPO_ROOT), str(HERE)]
from viewer.sections.calibrate import calibrated_region, calibration_for_image
from viewer.sections.settings import Settings as S
from viewer.sections.geometry import draw_scale, lens_ok, marker_homography, plane_mm
from viewer.sections.gap_shape import analyse_gap

COCO_PATH = S.coco_dir
INPUT_DIR = S.data_dir
OUTPUT_DIR = S.model_dir
SHOW = "--show" in sys.argv           # preview each result: any key = next, q = quit

OVERLAY_ALPHA = 0.3                   # polygon overlay opacity
TAG_SCALE = 0.5                       # junction type font × draw_scale
SECTION_SCALE = 0.5                   # section mm label font × draw_scale
NUDGE_TRIES = 3                       # label moves away from the gap before it is skipped
JUNCTION_COLOR = (255, 0, 255)        # BGR; junction circles + type
UNTRUSTED_COLOR = (150, 150, 150)     # BGR; sections outside the calibrated lens region


# ------------------------------------------------------------------ drawing
def _label_box(img_shape: tuple, text: str, anchor: np.ndarray, direction: np.ndarray,
               dist: float, scale: float, thickness: int
               ) -> tuple[int, int, tuple[int, int, int, int]]:
    """Where a label lands: text origin (x, y) and its white box, clamped inside the image.

    The box sits `dist` px from `anchor` along unit `direction`, on the far side of the
    anchor, so it never reaches back over the point it labels.
    """
    pad = S.gap_label_pad_px
    (tw, th), base = cv.getTextSize(text, S.font, scale, thickness)
    bw, bh = tw + 2 * pad, th + base + 2 * pad
    # centre far enough along direction that the box edge is `dist` from the anchor
    c = anchor + direction * (dist + 0.5 * abs(bw * direction[0]) + 0.5 * abs(bh * direction[1]))
    x = int(np.clip(c[0] - tw / 2, pad, img_shape[1] - tw - pad))
    y = int(np.clip(c[1] + (th - base) / 2, th + pad, img_shape[0] - base - pad))
    return x, y, (x - pad, y - th - pad, x + tw + pad, y + base + pad)


def _place_labels(img: np.ndarray, labels: list[tuple], thickness: int,
                  gap_mask: np.ndarray) -> None:
    """Draw labels in the given order, keeping them off the gap and off each other.

    labels: [(text, anchor, direction, dist, scale, colour), ...], most important first.
    A label whose box touches gap_mask is pushed further along its direction (up to
    NUDGE_TRIES times); one still on the gap, or on a label already drawn, is skipped.
    """
    placed = []
    for text, anchor, direction, dist, scale, color in labels:
        anchor, direction = np.asarray(anchor, float), np.asarray(direction, float)
        (tw, th), base = cv.getTextSize(text, S.font, scale, thickness)
        step = max(tw, th + base)      # px; one box size further out per try
        for i in range(NUDGE_TRIES + 1):
            x, y, box = _label_box(img.shape, text, anchor, direction, dist + i * step,
                                   scale, thickness)
            on_gap = gap_mask[max(box[1], 0):box[3], max(box[0], 0):box[2]].any()
            if not on_gap:
                break
        if on_gap or any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3]
                         for b in placed):
            continue
        placed.append(box)
        cv.rectangle(img, box[:2], box[2:], S.gap_label_bg, -1)
        cv.putText(img, text, (x, y), S.font, scale, color, thickness, S.line)


def _ipt(p) -> tuple[int, int]:
    return int(round(p[0])), int(round(p[1]))


def _arm_line(arm: dict) -> str:
    """Header line for one arm: id, orientation, length, width stats (+ per side)."""
    st = arm["gap_mm"]
    w = (f"w min {st['min']:.1f} / mean {st['mean']:.1f} / max {st['max']:.1f} mm (n={st['n']})"
         if st else "no sections")
    sides = ""
    if len(arm["segments"]) > 1:
        sides = " | per side: " + ", ".join(
            f"{sg['from']}->{sg['to']} {sg['gap_mm']['mean']:.1f}" if sg["gap_mm"]
            else f"{sg['from']}->{sg['to']} -" for sg in arm["segments"])
    out = arm.get("outside_calibration", 0)
    flag = f" | {out} outside calibration" if out else ""
    return f"A{arm['id']} {arm['orientation']}  L={arm['length_mm']:.0f} mm  {w}{sides}{flag}"


def _header(out: np.ndarray, lines: list[tuple[str, tuple]], scale: float,
            thickness: int) -> np.ndarray:
    """Add a white band ABOVE the image with one text line per (text, colour).

    One font size for all lines, shrunk until the widest line fits the image width.
    """
    s = S.gap_summary_scale * scale
    max_w = out.shape[1] - S.gap_band_pad_px
    while max(cv.getTextSize(t, S.font, s, thickness)[0][0] for t, _ in lines) > max_w:
        s *= S.gap_font_shrink                             # shrink to fit narrow images
    (_, th), base = cv.getTextSize("Ag", S.font, s, thickness)
    row = th + base + int(0.5 * th)    # 0.5 × text height between header lines
    pad = S.gap_band_pad_px // 2
    band = 2 * pad + row * len(lines)
    out = cv.copyMakeBorder(out, band, 0, 0, 0, cv.BORDER_CONSTANT, value=S.gap_label_bg)
    for i, (text, color) in enumerate(lines):
        cv.putText(out, text, (pad, pad + th + i * row), S.font, s, color, thickness, S.line)
    return out


def annotate_gaps(frame: np.ndarray, polygons_px: list[np.ndarray], gaps: list[dict],
                  marker: np.ndarray) -> np.ndarray:
    """Overlay polygons, arm centre lines, sections (two points + line between), junctions.

    gaps: one dict per network with "shape" / "arms" / "junctions" in image px
    (see measure_image).
    Arms are not tagged on the image: each header line "A1 ...", "A2 ..." has the colour
    of its centre line. The header band sits ABOVE the photo together with the summary,
    so image y in the saved file is shifted down by the band height (stored as
    summary_band_px in the JSON).
    """
    out = frame.copy()
    scale, thickness = draw_scale(out)
    text_px = max(thickness // 2, 1)   # thinner strokes for the small on-image labels
    off = 4 * thickness    # label distance from its point / from the gap

    overlay = out.copy()
    gap_mask = np.zeros(out.shape[:2], np.uint8)   # labels must not cover this
    for poly in polygons_px:
        cv.fillPoly(overlay, [poly.astype(np.int32)], S.yellow, S.line)
        cv.fillPoly(gap_mask, [poly.astype(np.int32)], 255)
    gap_mask = cv.dilate(gap_mask, np.ones((off, off), np.uint8))
    out = cv.addWeighted(overlay, OVERLAY_ALPHA, out, 1.0 - OVERLAY_ALPHA, 0)
    cv.polylines(out, [marker.astype(np.int32)], True, S.green, thickness, S.line)

    arms = [arm for gap in gaps for arm in gap["arms"]]
    colors = [S.gap_arm_colors[i % len(S.gap_arm_colors)] for i in range(len(arms))]
    tags, extremes, others, widths, j_types = [], [], [], [], Counter()

    # 1. centre lines and junctions underneath ...
    for arm, color in zip(arms, colors):
        line = np.round(arm["polyline_px"]).astype(np.int32)
        cv.polylines(out, [line], arm["closed"], color, 1 * thickness, S.line)  # centre line
    for gap in gaps:
        for j in gap["junctions"]:
            c = _ipt(j["centre_px"])
            cv.circle(out, c, max(int(round(j["radius_px"])), thickness), JUNCTION_COLOR,
                      thickness, S.line)
            tags.append((j["type"], c, (1, 0), j["radius_px"] + off, TAG_SCALE * scale,
                         JUNCTION_COLOR))
            j_types[j["type"]] += 1

    # 2. ... then every section's line between its two points, points on top; sections
    # outside the calibrated lens region in grey (not in any stats)
    n_out = 0
    for arm in arms:
        secs = arm["sections"]
        for sec in secs:
            bad = sec.get("outside_calibration", False)
            cv.line(out, _ipt(sec["p1_px"]), _ipt(sec["p2_px"]),
                    UNTRUSTED_COLOR if bad else S.green, thickness, S.line)
        for sec in secs:
            for p in (sec["p1_px"], sec["p2_px"]):
                cv.circle(out, _ipt(p), 1 * thickness,
                          UNTRUSTED_COLOR if sec.get("outside_calibration") else S.red,
                          -1, S.line)  # end-point radius
        # section labels: this arm's min and max first, then the rest
        if secs:
            ws = [sec["gap_mm"] for sec in secs]
            ok = [i for i, sec in enumerate(secs) if not sec.get("outside_calibration")]
            first = ({min(ok, key=lambda i: ws[i]), max(ok, key=lambda i: ws[i])} if ok else set())
            n_out += len(secs) - len(ok)
            for i, sec in enumerate(secs):
                # label beyond the right (or lower, for a near-vertical section)
                # end-point, pointing away from the gap: one side per arm
                a, b = np.asarray(sec["p1_px"]), np.asarray(sec["p2_px"])
                axis = 0 if abs(a[0] - b[0]) >= abs(a[1] - b[1]) else 1
                p, q = (a, b) if a[axis] >= b[axis] else (b, a)
                d = p - q
                n = np.linalg.norm(d)
                lab = (f"{sec['gap_mm']:.1f}", p, d / n if n else (1, 0), off,
                       SECTION_SCALE * scale, S.blue if i in ok else UNTRUSTED_COLOR)
                (extremes if i in first else others).append(lab)
            widths += [ws[i] for i in ok]

    _place_labels(out, tags + extremes + others, text_px, gap_mask)

    if not widths:
        return out
    g = np.array(widths)
    j_txt = ", ".join(f"{t}x{n}" for t, n in sorted(j_types.items())) or "none"
    shapes = ", ".join(gap["shape"] for gap in gaps)
    lead = "" if shapes in (j_txt, "line") else f"{shapes} | "   # shape only when it adds info
    tail = f" | {n_out} outside calibration (grey)" if n_out else ""
    lines = [(f"{lead}{len(arms)} arms | junctions: {j_txt} | width min {g.min():.1f} / "
              f"mean {g.mean():.1f} / max {g.max():.1f} mm (n={len(g)}){tail}", S.red)]
    lines += [(_arm_line(arm), color) for arm, color in zip(arms, colors)]
    return _header(out, lines, scale, thickness)


# ------------------------------------------------------------------ networks
def _touching(a: np.ndarray, b: np.ndarray, tol: float) -> bool:
    """True if polygons a and b overlap or come within tol px of each other."""
    lo = np.maximum(a.min(axis=0), b.min(axis=0)) - tol
    hi = np.minimum(a.max(axis=0), b.max(axis=0)) + tol
    if np.any(lo > hi):                                   # bounding boxes apart
        return False
    for p, q in ((a, b), (b, a)):                         # a vertex inside / near the other
        q32 = q.astype(np.float32).reshape(-1, 1, 2)
        if any(cv.pointPolygonTest(q32, (float(x), float(y)), True) >= -tol for x, y in p):
            return True
    # edges crossing without a vertex inside (e.g. two strips crossing as a +)
    a0, a1 = a, np.roll(a, -1, axis=0)
    b0, b1 = b, np.roll(b, -1, axis=0)

    def cross(o, p, q):                                   # z of (p - o) x (q - o), broadcast
        return ((p[..., 0] - o[..., 0]) * (q[..., 1] - o[..., 1])
                - (p[..., 1] - o[..., 1]) * (q[..., 0] - o[..., 0]))

    A0, A1 = a0[:, None], a1[:, None]
    B0, B1 = b0[None], b1[None]
    return bool(np.any((cross(A0, A1, B0) * cross(A0, A1, B1) < 0)
                       & (cross(B0, B1, A0) * cross(B0, B1, A1) < 0)))


def _networks(polys: list[np.ndarray]) -> list[list[int]]:
    """Group polygon indices into networks of overlapping / touching polygons."""
    parent = list(range(len(polys)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            if _touching(polys[i], polys[j], 2.0):         # px; touching tolerance
                parent[root(j)] = root(i)
    groups = defaultdict(list)
    for i in range(len(polys)):
        groups[root(i)].append(i)
    return sorted(groups.values())


# ------------------------------------------------------------------ main step
def measure_image(
    image_path: Path, annotations: list[dict], n: int = S.gap_sections,
    out_dir: Path = OUTPUT_DIR, show: bool = False,
) -> dict[str, list[float]] | None:
    """Measure every gap network of one image. Returns {"<ann id>+<ann id>": [gap_mm, ...]}."""
    frame = cv.imread(str(image_path), cv.IMREAD_COLOR)
    if frame is None:
        print(f"{image_path.name}: could not read, skipped")
        return None
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    # K, D rotated to this photo's orientation (portrait / landscape)
    img_size = (frame.shape[1], frame.shape[0])
    cam_mat, dist_coef, lens_correction = calibration_for_image(image_path, img_size)
    if not lens_correction:
        calib_w, calib_h = S.calib_image_size
        print(f"{image_path.name}: {img_size[0]}x{img_size[1]} != calibration "
              f"{calib_w}x{calib_h} in any orientation, lens correction skipped")
        dist_coef = np.zeros_like(dist_coef)

    calib = marker_homography(gray, cam_mat, dist_coef)
    if calib is None:
        print(f"{image_path.name}: no valid ArUco marker, cannot calibrate")
        return None
    H, marker = calib

    def px_to_mm(pts):
        return plane_mm(pts, cam_mat, dist_coef, H)

    # where the lens model was measured (no lens correction = nothing to distrust)
    hull = calibrated_region(image_path, img_size) if lens_correction else None
    if lens_correction and hull is None:
        print(f"{image_path.name}: calibration has no calibrated-region hull (re-run "
              "calibration_script.py); only the lens round-trip is checked")

    def trusted(pts):
        if not lens_correction:
            return np.ones(len(pts), bool)
        return lens_ok(pts, cam_mat, dist_coef, hull)

    def r2(v):
        return [round(float(x), S.out_decimals) for x in v]

    polygons_px, owner = [], []                      # every polygon + its annotation id
    for ann in annotations:
        if ann.get("iscrowd") or not isinstance(ann["segmentation"], list):
            print(f"{image_path.name}: annotation {ann['id']} is RLE, skipped")
            continue
        for poly in ann["segmentation"]:          # a COCO annotation may have several parts
            polygons_px.append(np.float64(poly).reshape(-1, 2))
            owner.append(ann["id"])

    results, gaps_px, record = {}, [], []
    next_arm, next_junction = 1, 1                # ids unique over the whole image
    # networks top to bottom, so ids run down the image
    for group in sorted(_networks(polygons_px),
                        key=lambda g: min(polygons_px[i][:, 1].min() for i in g)):
        ann_ids = sorted({owner[i] for i in group})
        gap = analyse_gap([polygons_px[i] for i in group], n, px_to_mm,
                          first_arm=next_arm, first_junction=next_junction, trusted=trusted)
        next_arm += len(gap["arms"])
        next_junction += len(gap["junctions"])

        junctions = [{"id": j["id"], "type": j["type"], "degree": j["degree"],
                      "arms": j["arms"], "centre_px": r2(j["centre_px"]),
                      "centre_mm": r2(j["centre_mm"]), "radius_px": float(j["radius_px"])}
                     for j in gap["junctions"]]
        arms = []
        for arm in gap["arms"]:
            secs = [{"p1_px": r2(sc["p1_px"]), "p2_px": r2(sc["p2_px"]),
                     "p1_mm": r2(sc["p1_mm"]), "p2_mm": r2(sc["p2_mm"]),
                     "gap_mm": round(sc["gap_mm"], S.out_decimals),
                     "s_mm": round(sc["s_mm"], S.out_decimals),
                     "outside_calibration": sc["outside_calibration"],
                     "segment": sc["segment"]} for sc in arm["sections"]]
            arms.append({**{k: arm[k] for k in ("id", "orientation", "closed", "length_mm",
                                                "ends", "through", "gap_mm", "segments",
                                                "outside_calibration", "polyline_px")},
                         "sections": secs})
        gaps_px.append({"shape": gap["shape"], "arms": arms, "junctions": junctions})

        widths = [s["gap_mm"] for a in arms for s in a["sections"] if not s["outside_calibration"]]
        results["+".join(map(str, ann_ids))] = widths
        record.append({
            "annotation_ids": ann_ids,
            "shape": gap["shape"],
            "width_ref_mm": round(gap["width_mm"], S.out_decimals),
            "junctions": [{k: v for k, v in j.items() if k != "radius_px"} for j in junctions],
            "arms": [{k: v for k, v in a.items() if k != "polyline_px"} for a in arms],
            "gap_mm": ({"min": min(widths), "mean": round(float(np.mean(widths)), S.out_decimals),
                        "max": max(widths), "n": len(widths)} if widths else None),
        })

        jt = ", ".join(f"#{j['id']} {j['type']}" for j in junctions) or "none"
        print(f"{image_path.name}: annotations {'+'.join(map(str, ann_ids))}: {gap['shape']}, "
              f"{len(arms)} arms, junctions: {jt}")
        for a in arms:
            print(f"   {_arm_line(a)}")
            if a["outside_calibration"]:
                print(f"   warning: A{a['id']}: {a['outside_calibration']} sections outside the "
                      "calibrated lens region, left out of the stats (recalibrate with edge shots)")

    annotated = annotate_gaps(frame, polygons_px, gaps_px, marker)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv.imwrite(str(out_dir / f"{image_path.stem}_gaps{image_path.suffix}"), annotated)
    (out_dir / f"{image_path.stem}_gaps.json").write_text(json.dumps({
        "image": image_path.name,
        "marker_corners_px": marker.tolist(),
        "marker_length_mm": S.marker_length_mm,
        "lens_correction": lens_correction,
        # *_px coordinates are in the ORIGINAL image; in the saved _gaps image add
        # this many pixels to y (white summary band on top)
        "summary_band_px": annotated.shape[0] - frame.shape[0],
        "annotations": record,
    }, indent=2))

    if show:
        cv.namedWindow("gaps", cv.WINDOW_NORMAL)
        cv.imshow("gaps", annotated)
        if cv.waitKey(0) == ord("q"):
            raise SystemExit
    return results


def measure_coco(
    coco_path: Path = COCO_PATH, n: int = S.gap_sections, show: bool = False
) -> dict[str, dict[str, list[float]]]:
    """Measure every gap network in a COCO file. Returns {image_name: {ann_ids: [mm]}}."""
    coco = json.loads(Path(coco_path).read_text())
    gap_ids = {c["id"] for c in coco["categories"] if c["name"] == S.gap_category}
    by_image = defaultdict(list)
    for ann in coco["annotations"]:
        if ann["category_id"] in gap_ids:
            by_image[ann["image_id"]].append(ann)

    results = {}
    try:
        for img in coco["images"]:
            if img["id"] not in by_image:
                continue
            path = INPUT_DIR / img["file_name"]
            if not path.is_file():
                print(f"{img['file_name']}: not found in {INPUT_DIR}, skipped")
                continue
            res = measure_image(path, by_image[img["id"]], n=n, show=show)
            if res is not None:
                results[img["file_name"]] = res
    finally:
        if show:
            cv.destroyAllWindows()
    return results


if __name__ == "__main__":
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else S.gap_sections
    measure_coco(n=n, show=SHOW)
