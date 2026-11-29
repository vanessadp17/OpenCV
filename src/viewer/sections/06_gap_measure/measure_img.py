"""Measure the gap width along COCO "gap" polygon annotations, in mm.

For every annotated image:
1. calibrate on the ArUco marker: a homography maps image pixels to mm on the
   marker plane (plus lens correction when the image matches the calibration size)
2. split each gap polygon (image px) into arms and junctions (gap_shape.analyse_gap):
   straight, diagonal, curved, L, T, H, +, X shapes; arms continuing straight through a
   junction are one arm; centre lines re-centred between the polygon edges
3. per arm: sections = two points on the polygon edges, perpendicular to the arm on
   the marker plane, outside the junction zones; the line between them mapped to mm
   exactly like the manual two-point tool; end-to-end length; per-side stats
4. draw the overlay, centre lines, sections, junctions and short A1/A2 tags; the summary
   and one line per arm go in a header band; save the image + JSON to
   Settings.model_dir and return the widths in mm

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
from viewer.sections.calibrate import calibration_for_image
from viewer.sections.settings import Settings as S
from viewer.sections.geometry import draw_scale, marker_homography, plane_mm, redistort
from viewer.sections.gap_shape import analyse_gap

COCO_PATH = S.coco_dir
INPUT_DIR = S.data_dir
OUTPUT_DIR = S.model_dir
SHOW = "--show" in sys.argv           # preview each result: any key = next, q = quit

OVERLAY_ALPHA = 0.3                   # polygon overlay opacity
TAG_SCALE = 1.2                       # arm tag / junction type font × draw_scale
JUNCTION_COLOR = (255, 0, 255)        # BGR; junction circles + type


# ------------------------------------------------------------------ drawing
def _label_box(img_shape: tuple, text: str, org: tuple[int, int], scale: float,
               thickness: int) -> tuple[int, int, tuple[int, int, int, int]]:
    """Where a label lands: text origin (x, y) and its white box, clamped inside the image."""
    pad = S.gap_label_pad_px
    (tw, th), base = cv.getTextSize(text, S.font, scale, thickness)
    x = int(np.clip(org[0], pad, img_shape[1] - tw - pad))
    y = int(np.clip(org[1], th + pad, img_shape[0] - base - pad))
    return x, y, (x - pad, y - th - pad, x + tw + pad, y + base + pad)


def _place_labels(img: np.ndarray, labels: list[tuple], thickness: int) -> None:
    """Draw labels in the given order, skipping any whose box overlaps one already drawn.

    labels: [(text, org, scale, colour), ...], most important first.
    """
    placed = []
    for text, org, scale, color in labels:
        x, y, box = _label_box(img.shape, text, org, scale, thickness)
        if any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3]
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
    return f"A{arm['id']} {arm['orientation']}  L={arm['length_mm']:.0f} mm  {w}{sides}"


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

    gaps: one dict per polygon with "arms" / "junctions" in image px (see measure_image).
    Arms are tagged "A1", "A2", ... on the image; their details go in a header band ABOVE
    the photo together with the summary, so image y in the saved file is shifted down by
    the band height (stored as summary_band_px in the JSON).
    """
    out = frame.copy()
    scale, thickness = draw_scale(out)
    off = 8 * thickness    # label distance from its point

    overlay = out.copy()
    for poly in polygons_px:
        cv.fillPoly(overlay, [poly.astype(np.int32)], S.yellow, S.line)
    out = cv.addWeighted(overlay, OVERLAY_ALPHA, out, 1.0 - OVERLAY_ALPHA, 0)
    cv.polylines(out, [marker.astype(np.int32)], True, S.green, thickness, S.line)

    arms = [arm for gap in gaps for arm in gap["arms"]]
    colors = [S.gap_arm_colors[i % len(S.gap_arm_colors)] for i in range(len(arms))]
    tags, extremes, others, widths, j_types = [], [], [], [], Counter()

    # 1. centre lines and junctions underneath ...
    for arm, color in zip(arms, colors):
        line = np.round(arm["polyline_px"]).astype(np.int32)
        cv.polylines(out, [line], arm["closed"], color, 1 * thickness, S.line)  # centre line
        mid = _ipt(line[len(line) // 2])
        tags.append((f"A{arm['id']}", (mid[0] + off, mid[1] - off), TAG_SCALE * scale, color))
    for gap in gaps:
        for j in gap["junctions"]:
            c = _ipt(j["centre_px"])
            cv.circle(out, c, max(int(round(j["radius_px"])), thickness), JUNCTION_COLOR,
                      thickness, S.line)
            tags.append((j["type"], (c[0] + int(j["radius_px"]) + off, c[1]),
                         TAG_SCALE * scale, JUNCTION_COLOR))
            j_types[j["type"]] += 1

    # 2. ... then every section's line between its two points, points on top
    for arm in arms:
        secs = arm["sections"]
        for sec in secs:
            cv.line(out, _ipt(sec["p1_px"]), _ipt(sec["p2_px"]), S.green, thickness, S.line)
        for sec in secs:
            for p in (sec["p1_px"], sec["p2_px"]):
                cv.circle(out, _ipt(p), 1 * thickness, S.red, -1, S.line)  # end-point radius
        # section labels: this arm's min and max first, then the rest
        if secs:
            ws = [sec["gap_mm"] for sec in secs]
            first = {int(np.argmin(ws)), int(np.argmax(ws))}
            for i, sec in enumerate(secs):
                right = max(_ipt(sec["p1_px"]), _ipt(sec["p2_px"]))
                lab = (f"{sec['gap_mm']:.1f}", (right[0] + off, right[1] + off // 2),
                       1.1 * scale, S.blue)   # section label font
                (extremes if i in first else others).append(lab)
            widths += ws

    _place_labels(out, tags + extremes + others, thickness)

    if not widths:
        return out
    g = np.array(widths)
    j_txt = ", ".join(f"{t}x{n}" for t, n in sorted(j_types.items())) or "none"
    lines = [(f"{len(arms)} arms | junctions: {j_txt} | width min {g.min():.1f} / "
              f"mean {g.mean():.1f} / max {g.max():.1f} mm (n={len(g)})", S.red)]
    lines += [(_arm_line(arm), color) for arm, color in zip(arms, colors)]
    return _header(out, lines, scale, thickness)


# ------------------------------------------------------------------ main step
def measure_image(
    image_path: Path, annotations: list[dict], n: int = S.gap_sections,
    out_dir: Path = OUTPUT_DIR, show: bool = False,
) -> dict[int, list[float]] | None:
    """Measure every gap annotation of one image. Returns {annotation_id: [gap_mm, ...]}."""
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
    H_inv = np.linalg.inv(H)

    def px_to_mm(pts):
        return plane_mm(pts, cam_mat, dist_coef, H)

    def mm_to_px(pts):
        und = cv.perspectiveTransform(np.float64(pts).reshape(-1, 1, 2), H_inv).reshape(-1, 2)
        return redistort(und, cam_mat, dist_coef) if lens_correction else und

    def r2(v):
        return [round(float(x), S.out_decimals) for x in v]

    results, polygons_px, gaps_px, record = {}, [], [], []
    for ann in annotations:
        if ann.get("iscrowd") or not isinstance(ann["segmentation"], list):
            print(f"{image_path.name}: annotation {ann['id']} is RLE, skipped")
            continue
        for poly in ann["segmentation"]:          # a COCO annotation may have several parts
            poly_px = np.float64(poly).reshape(-1, 2)
            gap = analyse_gap(poly_px, n, px_to_mm, mm_to_px)

            junctions = [{"id": j["id"], "type": j["type"], "degree": j["degree"],
                          "centre_px": r2(j["centre_px"]), "centre_mm": r2(j["centre_mm"]),
                          "radius_mm": round(j["radius_mm"], S.out_decimals),
                          "radius_px": float(j["radius_px"])}
                         for j in gap["junctions"]]
            arms = []
            for arm in gap["arms"]:
                secs = [{"p1_px": r2(sc["p1_px"]), "p2_px": r2(sc["p2_px"]),
                         "p1_mm": r2(sc["p1_mm"]), "p2_mm": r2(sc["p2_mm"]),
                         "gap_mm": round(sc["gap_mm"], S.out_decimals),
                         "segment": sc["segment"]} for sc in arm["sections"]]
                arms.append({**{k: arm[k] for k in ("id", "orientation", "closed", "length_mm",
                                                    "ends", "through", "gap_mm", "segments",
                                                    "polyline_px")},
                             "sections": secs})
            polygons_px.append(poly_px)
            gaps_px.append({"arms": arms, "junctions": junctions})

            widths = [s["gap_mm"] for a in arms for s in a["sections"]]
            results.setdefault(ann["id"], []).extend(widths)
            record.append({
                "annotation_id": ann["id"],
                "width_ref_mm": round(gap["width_mm"], S.out_decimals),
                "junctions": [{k: v for k, v in j.items() if k != "radius_px"} for j in junctions],
                "arms": [{k: v for k, v in a.items() if k != "polyline_px"} for a in arms],
                "gap_mm": ({"min": min(widths), "mean": round(float(np.mean(widths)), S.out_decimals),
                            "max": max(widths), "n": len(widths)} if widths else None),
            })

            jt = ", ".join(f"#{j['id']} {j['type']}" for j in junctions) or "none"
            print(f"{image_path.name}: annotation {ann['id']}: {len(arms)} arms, junctions: {jt}")
            for a in arms:
                print(f"   {_arm_line(a)}")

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
) -> dict[str, dict[int, list[float]]]:
    """Measure every gap annotation in a COCO file. Returns {image_name: {ann_id: [mm]}}."""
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
