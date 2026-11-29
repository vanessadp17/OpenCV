"""Measure the gap width along COCO "gap" polygon annotations, in mm.

For every annotated image:
1. calibrate on the ArUco marker: a homography maps image pixels to mm on the
   marker plane (plus lens correction when the image matches the calibration size)
2. split each gap polygon into arms and junctions (gap_shape.analyse_gap): straight,
   diagonal, curved, L, T, H, +, X shapes; arms continuing straight through a
   junction are one arm
3. per arm: cross-sections edge to edge, perpendicular to that arm, outside the
   junction zones; end-to-end length; per-side stats around each junction
4. draw the overlay, arm centre lines, sections, junctions and labels; save the
   image + JSON to Settings.model_dir and return the widths in mm

The gap must lie on (roughly) the same plane as the marker. Tunables: settings.py.

    python measure_img.py [--show] [--n N]   (N default: Settings.gap_sections)
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path[:0] = [str(REPO_ROOT), str(HERE)]
from calibrate import calibration_for_image
from settings import Settings
from geometry import draw_scale, redistort, undistort, marker_homography
from gap_shape import analyse_gap

COCO_PATH = Settings.coco_dir
INPUT_DIR = Settings.data_dir
OUTPUT_DIR = Settings.model_dir
SHOW = "--show" in sys.argv           # preview each result: any key = next, q = quit


# ------------------------------------------------------------------ drawing
def _label_box(img_shape: tuple, text: str, org: tuple[int, int], scale: float,
               thickness: int) -> tuple[int, int, tuple[int, int, int, int]]:
    """Where a label lands: text origin (x, y) and its white box, clamped inside the image."""
    pad = Settings.gap_label_pad_px
    (tw, th), base = cv.getTextSize(text, Settings.font, scale, thickness)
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
        cv.rectangle(img, box[:2], box[2:], Settings.gap_label_bg, -1)
        cv.putText(img, text, (x, y), Settings.font, scale, color, thickness, Settings.line)


def _ipt(p) -> tuple[int, int]:
    return int(round(p[0])), int(round(p[1]))


def annotate_gaps(frame: np.ndarray, polygons_px: list[np.ndarray], gaps: list[dict],
                  marker: np.ndarray) -> np.ndarray:
    """Overlay polygons, arm centre lines, sections, junctions and labels.

    gaps: one dict per polygon with "arms" / "junctions" already in image px
    (see measure_image). A summary band is added ABOVE the photo, so image y in the
    saved file is shifted down by its height (stored as summary_band_px in the JSON).
    """
    S = Settings
    out = frame.copy()
    scale, thickness = draw_scale(out)
    off = S.gap_label_offset * thickness

    overlay = out.copy()
    for poly in polygons_px:
        cv.fillPoly(overlay, [poly.astype(np.int32)], S.yellow, S.line)
    out = cv.addWeighted(overlay, S.gap_overlay_alpha, out, 1.0 - S.gap_overlay_alpha, 0)
    cv.polylines(out, [marker.astype(np.int32)], True, S.green, thickness, S.line)

    tags, extremes, others, widths, j_types = [], [], [], [], Counter()
    arm_no = 0
    for gap in gaps:
        for j in gap["junctions"]:
            c = _ipt(j["centre_px"])
            cv.circle(out, c, max(int(round(j["radius_px"])), thickness), S.gap_junction_color,
                      thickness, S.line)
            tags.append((j["type"], (c[0] + int(j["radius_px"]) + off, c[1]),
                         S.gap_tag_scale * scale, S.gap_junction_color))
            j_types[j["type"]] += 1
        for arm in gap["arms"]:
            color = S.gap_arm_colors[arm_no % len(S.gap_arm_colors)]
            arm_no += 1
            line = np.round(arm["polyline_px"]).astype(np.int32)
            cv.polylines(out, [line], arm["closed"], color,
                         S.gap_centre_line_px * thickness, S.line)
            secs = arm["sections"]
            for sec in secs:
                p1, p2 = _ipt(sec["p1_px"]), _ipt(sec["p2_px"])
                cv.line(out, p1, p2, S.green, thickness, S.line)
                for p in (p1, p2):
                    cv.circle(out, p, S.gap_point_radius * thickness, S.red, -1, S.line)
            if arm["gap_mm"]:
                mid = _ipt(line[len(line) // 2])
                tags.append((f"A{arm['id']} {arm['orientation']} L={arm['length_mm']:.0f} mm "
                             f"w={arm['gap_mm']['mean']:.1f} mm",
                             (mid[0] + off, mid[1] - off), S.gap_tag_scale * scale, color))
            # section labels: this arm's min and max first, then the rest
            if secs:
                ws = [s["gap_mm"] for s in secs]
                first = {int(np.argmin(ws)), int(np.argmax(ws))}
                for i, sec in enumerate(secs):
                    right = max(_ipt(sec["p1_px"]), _ipt(sec["p2_px"]))
                    lab = (f"{sec['gap_mm']:.1f}", (right[0] + off, right[1] + off // 2),
                           S.gap_label_scale * scale, S.blue)
                    (extremes if i in first else others).append(lab)
                widths += ws

    _place_labels(out, tags + extremes + others, thickness)

    if widths:
        g = np.array(widths)
        arms_txt = ", ".join(f"{t}x{n}" for t, n in sorted(j_types.items())) or "none"
        text = (f"{arm_no} arms | junctions: {arms_txt} | width min {g.min():.1f} / "
                f"mean {g.mean():.1f} / max {g.max():.1f} mm (n={len(g)})")
        s = S.gap_summary_scale * scale
        while cv.getTextSize(text, S.font, s, thickness)[0][0] > out.shape[1] - S.gap_band_pad_px:
            s *= S.gap_font_shrink                         # shrink to fit narrow images
        (_, th), base = cv.getTextSize(text, S.font, s, thickness)
        band = th + base + S.gap_band_pad_px
        pad = S.gap_band_pad_px // 2
        out = cv.copyMakeBorder(out, band, 0, 0, 0, cv.BORDER_CONSTANT, value=S.gap_label_bg)
        cv.putText(out, text, (pad, pad + th), S.font, s, S.red, thickness, S.line)
    return out


# ------------------------------------------------------------------ main step
def measure_image(
    image_path: Path, annotations: list[dict], n: int = Settings.gap_sections,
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
        calib_w, calib_h = Settings.calib_image_size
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
        und = undistort(pts, cam_mat, dist_coef).reshape(-1, 1, 2)
        return cv.perspectiveTransform(und, H).reshape(-1, 2).astype(np.float64)

    def mm_to_px(pts):
        und = cv.perspectiveTransform(np.float64(pts).reshape(-1, 1, 2), H_inv).reshape(-1, 2)
        return redistort(und, cam_mat, dist_coef) if lens_correction else und

    def r2(v):
        return [round(float(x), Settings.out_decimals) for x in v]

    results, polygons_px, gaps_px, record = {}, [], [], []
    for ann in annotations:
        if ann.get("iscrowd") or not isinstance(ann["segmentation"], list):
            print(f"{image_path.name}: annotation {ann['id']} is RLE, skipped")
            continue
        for poly in ann["segmentation"]:          # a COCO annotation may have several parts
            poly_px = np.float32(poly).reshape(-1, 2)
            gap = analyse_gap(px_to_mm(poly_px), n, mm_to_px)

            junctions = []
            for j in gap["junctions"]:
                c_px = mm_to_px([j["centre_mm"]])[0]
                edge_px = mm_to_px([j["centre_mm"] + np.array([j["radius_mm"], 0.0])])[0]
                junctions.append({"id": j["id"], "type": j["type"], "degree": j["degree"],
                                  "centre_px": r2(c_px), "centre_mm": r2(j["centre_mm"]),
                                  "radius_mm": round(j["radius_mm"], Settings.out_decimals),
                                  "radius_px": float(np.linalg.norm(edge_px - c_px))})
            arms = []
            for arm in gap["arms"]:
                secs = []
                for a_mm, b_mm, w, seg in arm["sections"]:
                    p1, p2 = mm_to_px([a_mm, b_mm])
                    secs.append({"p1_px": r2(p1), "p2_px": r2(p2), "p1_mm": r2(a_mm),
                                 "p2_mm": r2(b_mm), "gap_mm": round(w, Settings.out_decimals), "segment": seg})
                arms.append({"id": arm["id"], "orientation": arm["orientation"],
                             "closed": arm["closed"], "length_mm": arm["length_mm"],
                             "ends": arm["ends"], "through": arm["through"],
                             "gap_mm": arm["gap_mm"], "segments": arm["segments"],
                             "sections": secs,
                             "polyline_px": mm_to_px(arm["polyline_mm"])})
            polygons_px.append(poly_px)
            gaps_px.append({"arms": arms, "junctions": junctions})

            widths = [s["gap_mm"] for a in arms for s in a["sections"]]
            results.setdefault(ann["id"], []).extend(widths)
            record.append({
                "annotation_id": ann["id"],
                "width_ref_mm": round(gap["width_mm"], Settings.out_decimals),
                "junctions": [{k: v for k, v in j.items() if k != "radius_px"} for j in junctions],
                "arms": [{k: v for k, v in a.items() if k != "polyline_px"} for a in arms],
                "gap_mm": ({"min": min(widths), "mean": round(float(np.mean(widths)), Settings.out_decimals),
                            "max": max(widths), "n": len(widths)} if widths else None),
            })

            jt = ", ".join(f"#{j['id']} {j['type']}" for j in junctions) or "none"
            print(f"{image_path.name}: annotation {ann['id']}: {len(arms)} arms, junctions: {jt}")
            for a in arms:
                st = a["gap_mm"]
                w_txt = (f"min {st['min']:.1f} / mean {st['mean']:.1f} / max {st['max']:.1f} mm "
                         f"({st['n']} sections)") if st else "no sections"
                sides = ""
                if len(a["segments"]) > 1:
                    sides = " | per side: " + ", ".join(
                        f"{s['from']}->{s['to']} {s['gap_mm']['mean']:.1f}" if s["gap_mm"]
                        else f"{s['from']}->{s['to']} -" for s in a["segments"])
                print(f"   A{a['id']} {a['orientation']:10s} L={a['length_mm']:.0f} mm  "
                      f"width {w_txt}{sides}")

    annotated = annotate_gaps(frame, polygons_px, gaps_px, marker)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv.imwrite(str(out_dir / f"{image_path.stem}_gaps{image_path.suffix}"), annotated)
    (out_dir / f"{image_path.stem}_gaps.json").write_text(json.dumps({
        "image": image_path.name,
        "marker_corners_px": marker.tolist(),
        "marker_length_mm": Settings.marker_length_mm,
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
    coco_path: Path = COCO_PATH, n: int = Settings.gap_sections, show: bool = False
) -> dict[str, dict[int, list[float]]]:
    """Measure every gap annotation in a COCO file. Returns {image_name: {ann_id: [mm]}}."""
    coco = json.loads(Path(coco_path).read_text())
    gap_ids = {c["id"] for c in coco["categories"] if c["name"] == Settings.gap_category}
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
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else Settings.gap_sections
    measure_coco(n=n, show=SHOW)
