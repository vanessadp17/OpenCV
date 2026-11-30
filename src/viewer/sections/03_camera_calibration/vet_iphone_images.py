"""Vet native iPhone Camera-app photos before calibration.

The Camera app can't show a live chessboard overlay, so the workflow is:
  1. shoot ~10 photos in the Camera app, AirDrop them into images/iphone_inbox/
  2. run this script: every photo is checked and moved to
       images/iphone/            -> accepted, used by calibration_script.py
       images/iphone_rejected/   -> rejected, reason in the printout
     HEIC originals are converted to JPG and kept in images/iphone_originals/
  3. look at the coverage map + "still missing" list, shoot those poses, repeat
  4. when it says "enough", set Settings.calib_device = "iphone" and run calibration_script.py

Shooting checklist:
  - board glued flat on rigid card / foam, matte print, even light, no glare
  - Photo mode at 1x. Settings > Camera > Macro Control ON, then turn the macro
    toggle off in the Camera app, so iOS does not switch to the ultra-wide lens up close.
    No Portrait mode, Live Photo off
  - shoot BOTH portrait and landscape (marker photos may be either). They are the same
    5712x4284 sensor image turned, so they go into one calibration; with enough of each,
    calibration_script.py also checks that both orientations give the same camera
  - whole board in frame, sharp (tap the board to focus, hold still)
  - keep the board roughly upright in the photo (tilt it, but don't turn it more than
    ~45 deg in the image plane), so the corners get the same numbering in every photo
  - EDGES: the lens model is only known where corners were. Each image edge is split into
    5 segments (calibrate.EDGE_SEGMENTS) and every segment needs a photo with a corner
    close to that edge. Stand ~0.8-1.2 m away so the board is small, keep the WHOLE board
    in frame, and slide it along each edge in 5 steps (top, bottom, left, right; the frame
    corners count for both edges). Portrait and landscape shots both count
  - some shots filling most of the frame, some tilted 30-45 deg left / right / up / down
"""
import shutil
import subprocess
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from viewer.sections.calibrate import (EDGE_BAND, EDGE_MIN_PHOTOS, EDGE_SEGMENTS, EDGES, board_object_points,
                                       edge_coverage, find_board, image_orientation, missing_edges,
                                       to_sensor, upright_size)
from viewer.sections.exif import read_exif
from viewer.sections.settings import Settings as S
from viewer.sections.utils import check_dir

SENSOR_SIZE = tuple(S.image_sizes["iphone"])  # (width, height) as stored; coverage is counted here
GRID_COLS, GRID_ROWS = (3, 3)                 # image regions (cols, rows): corner counts on the map
TILT_DEG = 25.0             # deg; board tilted more than this counts as a "tilted" shot
CLOSE_BOARD_FRAC = 0.35     # board hull area / image area above this = "close" shot
MIN_IMAGES = 30             # accepted images wanted
MIN_TILTED = 10             # tilted shots wanted
MIN_CLOSE = 3               # close shots wanted
MIN_PER_ORIENTATION = 15    # accepted shots wanted held portrait AND landscape
MAP_ALPHA = 0.35            # opacity of the red fill on uncovered regions


def lens_key(exif: dict) -> tuple | None:
    """What identifies 'the same camera': lens model + real focal length."""
    if "LensModel" not in exif and "FocalLength" not in exif:
        return None
    return exif.get("LensModel"), round(float(exif.get("FocalLength", 0)), 2)


def convert_heic(path: Path) -> Path:
    """HEIC -> JPG next to it with macOS sips (keeps EXIF); original goes to iphone_originals/."""
    jpg = path.with_suffix(".jpg")
    subprocess.run(
        ["sips", "-s", "format", "jpeg", "-s", "formatOptions", "best", str(path), "--out", str(jpg)],
        check=True, capture_output=True,
    )
    shutil.move(path, unique(S.iphone_originals_dir / path.name))
    return jpg


def unique(dst: Path) -> Path:
    """dst, or dst with _1, _2 ... appended if it already exists (never overwrite)."""
    k, out = 1, dst
    while out.exists():
        out = dst.with_name(f"{dst.stem}_{k}{dst.suffix}")
        k += 1
    return out


def analyse(path: Path) -> dict:
    """Board corners + quality stats of one photo; 'reason' is set when it is unusable."""
    info = {"file": path.name, "exif": read_exif(path), "reason": None}
    image = cv.imread(str(path))              # applies the EXIF orientation
    if image is None:
        return info | {"reason": "could not be read"}
    size = image.shape[1::-1]
    orientation, _ = image_orientation(path, size)
    info["orientation"] = orientation
    if size != upright_size(orientation, SENSOR_SIZE):
        return info | {"reason": f"size {size[0]}x{size[1]} is not {SENSOR_SIZE[0]}x{SENSOR_SIZE[1]} "
                                 "in any orientation (not the 1x 24 MP photo mode?)"}
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    corners = find_board(gray, method="subpix")   # fast; calibration re-detects with its own method
    if corners is None:
        return info | {"reason": "board not found (whole board in frame? glare?)"}
    pts = corners.reshape(-1, 2)

    edge_px = cv.estimateChessboardSharpness(gray, S.chessboard_dim, corners)[0][0]
    w, h = size
    area_frac = cv.contourArea(cv.convexHull(pts)) / (w * h)

    # tilt between board normal and camera axis, with a rough focal length guess
    f = 1.0 * w                               # rough focal length = 1.0 x image width (iPhone 1x lens)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    _, rvec, _ = cv.solvePnP(board_object_points(), pts, K, None)
    R, _ = cv.Rodrigues(rvec)
    tilt = float(np.degrees(np.arccos(min(1.0, abs(R[2, 2])))))

    # coverage is counted in the sensor frame, where portrait and landscape shots meet
    info |= {"pts": to_sensor(pts, orientation, SENSOR_SIZE), "edge_px": edge_px,
             "area_frac": area_frac, "tilt": tilt}
    if edge_px > S.vet_max_edge_px:
        info["reason"] = f"blurry (edge width {edge_px:.1f} px > {S.vet_max_edge_px} px)"
    return info


def coverage(all_pts: list[np.ndarray]) -> np.ndarray:
    """Corner count per grid region of the sensor frame, shape (rows, cols)."""
    w, h = SENSOR_SIZE
    counts = np.zeros((GRID_ROWS, GRID_COLS), int)
    for pts in all_pts:
        c = np.clip((pts[:, 0] / w * GRID_COLS).astype(int), 0, GRID_COLS - 1)
        r = np.clip((pts[:, 1] / h * GRID_ROWS).astype(int), 0, GRID_ROWS - 1)
        np.add.at(counts, (r, c), 1)
    return counts


def _segment_rect(edge: str, k: int, mw: int, mh: int) -> tuple[int, int, int, int]:
    """Map rectangle (x0, y0, x1, y1) of edge segment k on a mw x mh map."""
    bw, bh = int(EDGE_BAND * mw), int(EDGE_BAND * mh)
    sx0, sx1 = int(k * mw / EDGE_SEGMENTS), int((k + 1) * mw / EDGE_SEGMENTS)
    sy0, sy1 = int(k * mh / EDGE_SEGMENTS), int((k + 1) * mh / EDGE_SEGMENTS)
    return {"top": (sx0, 0, sx1, bh), "bottom": (sx0, mh - bh, sx1, mh),
            "left": (0, sy0, bw, sy1), "right": (mw - bw, sy0, mw, sy1)}[edge]


def save_map(all_pts: list[np.ndarray], counts: np.ndarray, cov: dict) -> None:
    """Coverage picture (sensor frame = landscape): corners of every accepted photo; edge
    segments green when covered, red when empty, with their photo count."""
    w, h = SENSOR_SIZE
    k = 1000 / max(w, h)                      # px; longest side of the saved coverage map
    mw, mh = int(w * k), int(h * k)
    canvas = np.full((mh, mw, 3), 255, np.uint8)
    overlay = canvas.copy()
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            x0, y0 = int(c * mw / GRID_COLS), int(r * mh / GRID_ROWS)
            x1, y1 = int((c + 1) * mw / GRID_COLS), int((r + 1) * mh / GRID_ROWS)
            cv.rectangle(canvas, (x0, y0), (x1, y1), (160, 160, 160), 1)
    for (edge, seg), n in cov.items():
        x0, y0, x1, y1 = _segment_rect(edge, seg, mw, mh)
        cv.rectangle(overlay, (x0, y0), (x1, y1), S.green if n >= EDGE_MIN_PHOTOS else S.red, -1)
    canvas = cv.addWeighted(overlay, MAP_ALPHA, canvas, 1 - MAP_ALPHA, 0)
    for (edge, seg), n in cov.items():
        x0, y0, x1, y1 = _segment_rect(edge, seg, mw, mh)
        cv.rectangle(canvas, (x0, y0), (x1, y1), (120, 120, 120), 1)
        cv.putText(canvas, str(n), ((x0 + x1) // 2 - 5, (y0 + y1) // 2 + 6), S.font, 1.2,
                   (0, 0, 0), 1, S.line)
    for i, pts in enumerate(all_pts):
        color = S.gap_arm_colors[i % len(S.gap_arm_colors)]
        hull = cv.convexHull((pts * k).astype(np.int32))
        cv.polylines(canvas, [hull], True, color, 1, S.line)
        for x, y in pts * k:
            cv.circle(canvas, (int(x), int(y)), 2, color, -1, S.line)
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            org = (int(c * mw / GRID_COLS) + 6 + int(EDGE_BAND * mw),   # inside the edge band
                   int(r * mh / GRID_ROWS) + 22 + int(EDGE_BAND * mh))
            cv.putText(canvas, str(counts[r, c]), org, S.font, 1.4, (0, 0, 0), 2, S.line)
    check_dir(S.vet_map_path.parent)
    cv.imwrite(str(S.vet_map_path), canvas)


def main() -> None:
    for d in (S.iphone_inbox_dir, S.iphone_accepted_dir, S.iphone_rejected_dir, S.iphone_originals_dir):
        check_dir(d)

    # convert HEIC first (OpenCV can't read it)
    for p in sorted(S.iphone_inbox_dir.iterdir()):
        if p.suffix.lower() in {".heic", ".heif"}:  # HEIC/HEIF photo extensions
            print(f"{p.name}: converting HEIC -> JPG")
            convert_heic(p)

    # already accepted photos: they count for coverage and fix the reference lens
    accepted = []
    for p in sorted(S.iphone_accepted_dir.iterdir()):
        if p.suffix.lower() in S.img_exts:
            info = analyse(p)
            if info["reason"]:
                print(f"{p.name}: already in iphone/ but {info['reason']} (move it out?)")
            else:
                accepted.append(info)
    ref_lens = next((lens_key(a["exif"]) for a in accepted if lens_key(a["exif"])), None)
    print(f"{len(accepted)} photos already accepted")

    new = sorted(p for p in S.iphone_inbox_dir.iterdir() if p.suffix.lower() in S.img_exts)
    if not new:
        print(f'No new photos in "{S.iphone_inbox_dir}"')
    n_ok = n_bad = 0
    for p in new:
        info = analyse(p)
        lens = lens_key(info["exif"])
        if not info["reason"]:
            if lens is None:
                print(f"{p.name}: no lens EXIF (edited / screenshot?), lens not checked")
            elif ref_lens is None:
                ref_lens = lens
                print(f"reference lens: {lens[0]} ({lens[1]} mm)")
            elif lens != ref_lens:
                info["reason"] = (f"different lens {lens[0]} ({lens[1]} mm), expected "
                                  f"{ref_lens[0]} ({ref_lens[1]} mm). Macro mode / zoom?")
        if info["reason"]:
            shutil.move(p, unique(S.iphone_rejected_dir / p.name))
            print(f"REJECT {p.name}: {info['reason']}")
            n_bad += 1
        else:
            shutil.move(p, unique(S.iphone_accepted_dir / p.name))
            accepted.append(info)
            print(f"ok     {p.name}: {S.orientation_names[info['orientation']]}, edge "
                  f"{info['edge_px']:.1f} px, board {info['area_frac']:.0%} of image, "
                  f"tilt {info['tilt']:.0f} deg")
            n_ok += 1
    if new:
        print(f"\nThis batch: {n_ok} accepted, {n_bad} rejected")

    # ---- what is still missing
    all_pts = [a["pts"] for a in accepted]
    counts = coverage(all_pts)
    cov = edge_coverage(all_pts, SENSOR_SIZE)
    save_map(all_pts, counts, cov)
    n_tilted = sum(a["tilt"] >= TILT_DEG for a in accepted)
    n_close = sum(a["area_frac"] >= CLOSE_BOARD_FRAC for a in accepted)
    n_portrait = sum(a["orientation"] in (6, 8) for a in accepted)
    n_landscape = len(accepted) - n_portrait
    empty = missing_edges(cov)
    n_covered = sum(n >= EDGE_MIN_PHOTOS for n in cov.values())

    print(f"\nAccepted total : {len(accepted)} / {MIN_IMAGES}")
    print(f"Tilted (>{TILT_DEG:.0f} deg): {n_tilted} / {MIN_TILTED}")
    print(f"Close (board >{CLOSE_BOARD_FRAC:.0%}): {n_close} / {MIN_CLOSE}")
    print(f"Portrait / landscape: {n_portrait} / {n_landscape} "
          f"(want {MIN_PER_ORIENTATION} of each)")
    print(f"Edge segments covered: {n_covered} / {len(EDGES) * EDGE_SEGMENTS} "
          f"(sensor frame = phone held landscape, home button / USB on the right)")
    for e in empty:
        print(f"  missing: {e}")
    print(f"Coverage map: {S.vet_map_path}")

    todo = []
    if empty:
        todo.append("board close to the empty edge segments above (whole board in frame, "
                    "~1 m away, corners as near the edge as possible)")
    if n_tilted < MIN_TILTED:
        todo.append(f"{MIN_TILTED - n_tilted} more shots with the board tilted 30-45 deg")
    if n_close < MIN_CLOSE:
        todo.append(f"{MIN_CLOSE - n_close} more close shots, board filling most of the frame "
                    "(phone ~25 cm from the board, put it in the image corners too)")
    for name, n in (("portrait", n_portrait), ("landscape", n_landscape)):
        if n < MIN_PER_ORIENTATION:
            todo.append(f"{MIN_PER_ORIENTATION - n} more shots with the phone held {name}")
    if len(accepted) < MIN_IMAGES:
        todo.append(f"{MIN_IMAGES - len(accepted)} more good photos in total")
    if todo:
        print("\nNOT enough yet. Next batch:\n  - " + "\n  - ".join(todo))
    else:
        print('\nEnough. Set Settings.calib_device = "iphone" and run calibration_script.py')


if __name__ == "__main__":
    main()
