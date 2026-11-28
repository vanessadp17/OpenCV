"""Split a gap polygon into arms and junctions, then measure every arm.

All geometry is in the marker plane (mm), so "perpendicular" is real-world
perpendicular. Pipeline (see analyse_gap):

1. rasterise the polygon into a mask; distance transform = local half-width
2. skeleton (1 px centre line) -> graph of open ends, junctions and branches
3. prune spurs (short side branches left by thinning at corners / ragged edges)
4. split branches at sharp turns (L corners); gentle curves stay one arm
5. pair branches that continue straight through a junction -> one arm
6. per arm: end-to-end length, orientation, stations outside junction zones,
   and at each station a cross-section edge to edge (nearest polygon edge on each
   side of the centre line, so a section never reaches into another arm)

Every tunable number is in settings.py (# 6. gap_measure).
"""
from typing import Callable

import cv2 as cv
import numpy as np

from settings import Settings

# 8-neighbourhood as (dy, dx), in ring order (N, NE, E, SE, S, SW, W, NW)
_RING = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
_EPS = 1e-9


# ------------------------------------------------------------------ polyline helpers
def _cumlen(pts: np.ndarray) -> np.ndarray:
    """Cumulative arc length along a polyline (starts at 0)."""
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])


def _length(pts: np.ndarray) -> float:
    return float(_cumlen(pts)[-1]) if len(pts) > 1 else 0.0


def _dedupe(pts: np.ndarray) -> np.ndarray:
    """Drop consecutive duplicate points (zero-length segments)."""
    if len(pts) < 2:
        return pts
    keep = np.concatenate([[True], np.linalg.norm(np.diff(pts, axis=0), axis=1) > _EPS])
    return pts[keep]


def _resample(pts: np.ndarray, step: float) -> np.ndarray:
    """Evenly spaced points (arc length `step`) along a polyline, ends kept."""
    pts = _dedupe(pts)
    if len(pts) < 2:
        return pts
    cum = _cumlen(pts)
    n = max(int(np.ceil(cum[-1] / step)), 1) + 1
    t = np.linspace(0.0, cum[-1], n)
    return np.stack([np.interp(t, cum, pts[:, 0]), np.interp(t, cum, pts[:, 1])], axis=1)


def _smooth(pts: np.ndarray, half: int, closed: bool) -> np.ndarray:
    """Moving average with half-window `half` points; open ends stay fixed."""
    n = len(pts)
    if half < 1 or n < 3:
        return pts
    if closed:
        idx = (np.arange(n)[:, None] + np.arange(-half, half + 1)[None, :]) % n
        return pts[idx].mean(axis=1)
    out = pts.copy()
    csum = np.vstack([np.zeros((1, 2)), np.cumsum(pts, axis=0)])
    for i in range(1, n - 1):
        h = min(half, i, n - 1 - i)                   # shrink the window near the ends
        out[i] = (csum[i + h + 1] - csum[i - h]) / (2 * h + 1)
    return out


def _at(pts: np.ndarray, cum: np.ndarray, s: float) -> np.ndarray:
    """Point at arc length s (clamped)."""
    s = float(np.clip(s, 0.0, cum[-1]))
    return np.array([np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])])


def _unit(v: np.ndarray) -> np.ndarray | None:
    n = float(np.linalg.norm(v))
    return v / n if n > _EPS else None


def _angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    """Unsigned angle between two vectors, degrees."""
    c = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + _EPS))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def _ray_hits(poly: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Signed distances s where the line c + s*d crosses the polygon's edges (exact)."""
    a = poly
    e = np.roll(poly, -1, axis=0) - a
    rhs = a - c
    det = e[:, 0] * d[1] - d[0] * e[:, 1]
    ok = np.abs(det) > _EPS
    det = np.where(ok, det, 1.0)
    s = (e[:, 0] * rhs[:, 1] - rhs[:, 0] * e[:, 1]) / det
    u = (d[0] * rhs[:, 1] - d[1] * rhs[:, 0]) / det
    return s[ok & (u >= 0.0) & (u < 1.0)]


# ------------------------------------------------------------------ 1. mask
class _Mask:
    """Polygon rasterised in mm space; px <-> mm mapping and distance transform."""

    def __init__(self, poly_mm: np.ndarray):
        S = Settings
        p32 = poly_mm.astype(np.float32).reshape(-1, 1, 2)
        area, perim = abs(cv.contourArea(p32)), cv.arcLength(p32, True)
        self.w0 = 2.0 * area / perim if perim > _EPS else 0.0          # rough gap width, mm
        lo, hi = poly_mm.min(axis=0), poly_mm.max(axis=0)
        span = float(max(hi - lo))
        margin = S.gap_mask_margin_px
        res = np.clip(S.gap_mask_px_per_width / max(self.w0, _EPS),
                      S.gap_mask_res_min, S.gap_mask_res_max)
        res = min(res, (S.gap_mask_max_side - 2 * margin) / max(span, _EPS))
        self.res = float(res)                                           # px per mm
        if self.w0 * self.res < S.gap_mask_min_width_px:
            print(f"warning: gap only {self.w0 * self.res:.1f} px wide in the mask "
                  f"(< {S.gap_mask_min_width_px}); arms/junctions may be unreliable")
        self.origin = lo - margin / self.res
        size = np.ceil((hi - lo) * self.res).astype(int) + 2 * margin + 1
        self.mask = np.zeros((size[1], size[0]), np.uint8)
        shift = S.gap_mask_subpixel_bits                                # sub-pixel vertices
        pts = np.round(self.to_px(poly_mm) * (1 << shift)).astype(np.int32)
        cv.fillPoly(self.mask, [pts], 255, cv.LINE_8, shift)
        self.dt = cv.distanceTransform(self.mask, cv.DIST_L2, cv.DIST_MASK_PRECISE)

    def to_px(self, mm: np.ndarray) -> np.ndarray:
        return (np.asarray(mm, dtype=np.float64) - self.origin) * self.res

    def to_mm(self, xy: np.ndarray) -> np.ndarray:
        return self.origin + np.asarray(xy, dtype=np.float64) / self.res

    def half_width(self, mm: np.ndarray) -> float:
        """Distance (mm) from a point to the nearest gap edge (half the local width)."""
        x, y = np.round(self.to_px(mm)).astype(int)
        h, w = self.dt.shape
        return float(self.dt[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]) / self.res


# ------------------------------------------------------------------ 2. skeleton graph
def _skeleton_graph(m: _Mask) -> tuple[dict, dict, float]:
    """Thin the mask and turn the centre line into nodes + branches (in mm).

    nodes:    id -> {"kind": "end" | "junction", "centre": mm, "half": mm}
    branches: id -> {"pts": (N, 2) mm incl. node centres, "a": node, "b": node, "closed"}
    Returns (nodes, branches, reference gap width in mm).
    """
    sk = cv.ximgproc.thinning(m.mask, thinningType=Settings.gap_thinning)
    ys, xs = np.nonzero(sk)
    P = set(zip(ys.tolist(), xs.tolist()))
    if not P:
        return {}, {}, m.w0
    width = 2.0 * float(np.median(m.dt[ys, xs])) / m.res               # typical gap width, mm

    def nbrs(p):
        return [(p[0] + dy, p[1] + dx) for dy, dx in _RING if (p[0] + dy, p[1] + dx) in P]

    def clusters(pixels: set) -> list[list]:
        """8-connected groups of the given pixels."""
        pixels, out = set(pixels), []
        while pixels:
            stack, group = [pixels.pop()], []
            while stack:
                q = stack.pop()
                group.append(q)
                for dy, dx in _RING:
                    r = (q[0] + dy, q[1] + dx)
                    if r in pixels:
                        pixels.discard(r)
                        stack.append(r)
            out.append(group)
        return out

    def mm(p):                                                          # (y, x) px -> mm
        return m.to_mm([p[1], p[0]])

    # node pixels: line ends (1 neighbour) and junctions. A junction is a blob of pixels
    # with >= 3 neighbours from which >= 3 separate lines leave; blobs with only 2 exits
    # are just staircase steps of a thin line and stay ordinary line pixels.
    node_of, nodes = {}, {}
    for p in P:
        if len(nbrs(p)) == 1:
            nid = len(nodes)
            nodes[nid] = {"kind": "end", "centre": mm(p), "half": m.dt[p] / m.res, "px": [p]}
            node_of[p] = nid
    busy = {p for p in P if p not in node_of and len(nbrs(p)) >= 3}
    for cluster in clusters(busy):
        members = set(cluster)
        exits = {r for q in cluster for r in nbrs(q) if r not in members}
        if len(clusters(exits)) < 3:
            continue
        nid = len(nodes)
        nodes[nid] = {"kind": "junction",
                      "centre": np.mean([mm(q) for q in cluster], axis=0),
                      "half": max(m.dt[q] for q in cluster) / m.res, "px": cluster}
        for q in cluster:
            node_of[q] = nid

    def is_4(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1

    visited, branches = set(), {}

    def walk(start_nid, prev, cur):
        """Follow the line from `cur` until it reaches a node pixel."""
        path = []
        while True:
            if cur in node_of:
                return path, node_of[cur]
            path.append(cur)
            visited.add(cur)
            cand = [q for q in nbrs(cur) if q != prev and (q in node_of or q not in visited)]
            cand = [q for q in cand if not (q in node_of and node_of[q] == start_nid and len(path) < 3)]
            if not cand:
                return path, None
            # prefer stopping at a node, then 4-neighbours (follows staircases pixel by pixel)
            cand.sort(key=lambda q: (q not in node_of, not is_4(cur, q)))
            prev, cur = cur, cand[0]

    def add_branch(a, b, path, closed=False):
        pts = [mm(q) for q in path]
        if a is not None:
            pts.insert(0, nodes[a]["centre"])
        if b is not None:
            pts.append(nodes[b]["centre"])
        pts = _dedupe(np.array(pts, dtype=np.float64))
        if len(pts) >= 2:
            branches[len(branches)] = {"pts": pts, "a": a, "b": b, "closed": closed}

    for nid in list(nodes):
        for p in nodes[nid]["px"]:
            for q in nbrs(p):
                if q in node_of or q in visited:
                    continue
                path, end = walk(nid, p, q)
                add_branch(nid, end, path)

    # leftovers: closed rings (no node at all) or fragments thinning left behind
    for p in list(P):
        if p in visited or p in node_of:
            continue
        path, end = walk(None, None, p)
        closed = end is None and len(path) > 2 and path[-1] in nbrs(path[0])
        if closed:
            add_branch(None, None, path + [path[0]], closed=True)
        elif _length(np.array([mm(q) for q in path])) >= Settings.gap_spur_factor * width:
            add_branch(None, end, path)

    # dangling branch ends (fragments) become their own "end" nodes
    for br in branches.values():
        for key, idx in (("a", 0), ("b", -1)):
            if br[key] is None and not br["closed"]:
                nid = max(nodes, default=-1) + 1
                nodes[nid] = {"kind": "end", "centre": br["pts"][idx], "half": 0.0, "px": []}
                br[key] = nid
    for nd in nodes.values():
        nd.pop("px", None)
    return nodes, branches, width


def _incident(branches: dict, nid: int) -> list[tuple[int, str]]:
    """(branch id, which end) pairs touching node nid; a self-loop counts twice."""
    out = []
    for bid, br in branches.items():
        if br["a"] == nid:
            out.append((bid, "a"))
        if br["b"] == nid:
            out.append((bid, "b"))
    return out


def _oriented(br: dict, from_end: str) -> np.ndarray:
    """Branch points starting at the given end."""
    return br["pts"] if from_end == "a" else br["pts"][::-1]


# ------------------------------------------------------------------ 3. prune spurs
def _prune(nodes: dict, branches: dict, width: float) -> None:
    """Remove short open side branches; heal junctions left with 2 branches."""
    spur = Settings.gap_spur_factor * width
    changed = True
    while changed:
        changed = False
        for bid in list(branches):
            br = branches[bid]
            if br["closed"]:
                continue
            kinds = {nodes[br["a"]]["kind"], nodes[br["b"]]["kind"]}
            if kinds == {"end", "junction"} and _length(br["pts"]) < spur:
                end = br["a"] if nodes[br["a"]]["kind"] == "end" else br["b"]
                del branches[bid]
                del nodes[end]
                changed = True
        for nid in list(nodes):
            nd = nodes[nid]
            if nd["kind"] != "junction":
                continue
            inc = _incident(branches, nid)
            if not inc:
                del nodes[nid]
                changed = True
            elif len(inc) == 1:
                nd["kind"] = "end"                       # junction lost all side branches
                changed = True
            elif len(inc) == 2:
                (b1, e1), (b2, e2) = inc
                if b1 == b2:                             # loop through this node -> ring
                    branches[b1].update(closed=True, a=None, b=None)
                else:                                    # join the two branches through it
                    p1 = _oriented(branches[b1], e1)[::-1]          # ... -> node
                    p2 = _oriented(branches[b2], e2)                # node -> ...
                    o1 = branches[b1]["b" if e1 == "a" else "a"]
                    o2 = branches[b2]["b" if e2 == "a" else "a"]
                    branches[b1] = {"pts": _dedupe(np.vstack([p1, p2])), "a": o1, "b": o2,
                                    "closed": False}
                    del branches[b2]
                del nodes[nid]
                changed = True


# ------------------------------------------------------------------ 4. corners
def _split_corners(nodes: dict, branches: dict, m: _Mask, width: float) -> None:
    """Resample + smooth every branch, then split it where it turns sharply (L corner)."""
    S = Settings
    step = width / S.gap_resample_per_width
    half = max(int(round(S.gap_smooth_window * width / step)), 1)
    win = max(int(round(S.gap_corner_window * width / step)), 1)
    for bid in list(branches):
        br = branches[bid]
        closed = br["closed"]
        pts = _resample(br["pts"], step)
        if closed and len(pts) > 2:
            pts = pts[:-1]                               # ring: drop the repeated first point
        pts = _smooth(pts, half, closed)
        n = len(pts)
        ang = np.zeros(n)
        idx = range(n) if closed else range(win, n - win)
        for i in idx:
            ang[i] = _angle_deg(pts[i] - pts[(i - win) % n], pts[(i + win) % n] - pts[i])
        cuts = [i for i in idx if ang[i] > S.gap_corner_deg and
                ang[i] >= ang[[(i + k) % n for k in range(-win, win + 1)]].max()]
        cuts = [c for j, c in enumerate(cuts) if j == 0 or c - cuts[j - 1] > win]
        if not cuts:
            br["pts"] = np.vstack([pts, pts[:1]]) if closed else pts
            continue
        corner_ids = []
        for c in cuts:
            nid = max(nodes, default=-1) + 1
            nodes[nid] = {"kind": "corner", "centre": pts[c], "half": m.half_width(pts[c])}
            corner_ids.append(nid)
        del branches[bid]
        if closed:                                       # ring: arms run corner -> corner
            order = cuts + [cuts[0] + n]
            for j in range(len(cuts)):
                seg = pts[[k % n for k in range(order[j], order[j + 1] + 1)]]
                branches[max(branches, default=-1) + 1] = {
                    "pts": seg, "a": corner_ids[j], "b": corner_ids[(j + 1) % len(cuts)],
                    "closed": False}
        else:
            bounds = [0] + cuts + [n - 1]
            ends = [br["a"]] + corner_ids + [br["b"]]
            for j in range(len(bounds) - 1):
                branches[max(branches, default=-1) + 1] = {
                    "pts": pts[bounds[j]:bounds[j + 1] + 1], "a": ends[j], "b": ends[j + 1],
                    "closed": False}


# ------------------------------------------------------------------ 5. junctions + arms
def _radius(nd: dict, width: float) -> float:
    """No-measure zone around a junction / corner, mm."""
    return nd["half"] + Settings.gap_junction_pad * width


def _leaving_dir(pts: np.ndarray, r: float, width: float) -> np.ndarray | None:
    """Direction of a branch leaving its first point, fitted just outside the junction zone."""
    cum = _cumlen(pts)
    a = min(r, cum[-1] / 2)
    b = min(r + Settings.gap_corner_window * width, cum[-1])
    d = _unit(_at(pts, cum, b) - _at(pts, cum, a))
    return d if d is not None else _unit(pts[-1] - pts[0])


def _pair_through(nodes: dict, branches: dict, width: float, axis_px: Callable) -> dict:
    """Pair branches that continue straight through each junction; set junction types.

    Returns links: (branch, end) -> (branch, end) for every straight-through pair.
    """
    S = Settings
    links = {}
    for nid, nd in nodes.items():
        if nd["kind"] == "corner":
            nd.update(type="L", degree=2)
            continue
        if nd["kind"] != "junction":
            continue
        inc = _incident(branches, nid)
        r = _radius(nd, width)
        dirs = [_leaving_dir(_oriented(branches[b], e), r, width) for b, e in inc]
        cand = []
        for i in range(len(inc)):
            for j in range(i + 1, len(inc)):
                if dirs[i] is None or dirs[j] is None or inc[i][0] == inc[j][0]:
                    continue
                dev = 180.0 - _angle_deg(dirs[i], dirs[j])        # 0 = perfectly straight
                if dev <= S.gap_straight_deg:
                    cand.append((dev, i, j))
        used, pairs = set(), 0
        for _, i, j in sorted(cand):
            if i in used or j in used:
                continue
            used |= {i, j}
            links[inc[i]] = inc[j]
            links[inc[j]] = inc[i]
            pairs += 1
        deg = len(inc)
        if deg == 3:
            typ = "T" if pairs else "Y"
        elif deg == 4 and pairs == 2:
            on_axis = all(d is not None and axis_px(nd["centre"], d) for d in dirs)
            typ = "+" if on_axis else "X"
        else:
            typ = f"J{deg}"
        nd.update(type=typ, degree=deg)
    return links


def _build_arms(nodes: dict, branches: dict, links: dict) -> list[dict]:
    """Chain branches through their straight-through links into arms."""
    arms, used = [], set()

    def other(e):
        return "b" if e == "a" else "a"

    for bid in branches:
        if bid in used:
            continue
        # walk backwards to the start of the chain (or around a loop)
        cur, end, seen = bid, "a", {bid}
        while (cur, end) in links:
            nb, ne = links[(cur, end)]
            if nb in seen:
                break
            seen.add(nb)
            cur, end = nb, other(ne)
        # walk forwards collecting oriented branches
        start_node = branches[cur][end] if not branches[cur]["closed"] else None
        parts, through, closed = [], [], branches[cur]["closed"]
        b, e = cur, end
        while True:
            used.add(b)
            pts = _oriented(branches[b], e)
            parts.append(pts)
            out_end = other(e)
            nxt = links.get((b, out_end))
            if nxt is None or nxt[0] in used:
                end_node = branches[b][out_end] if not branches[b]["closed"] else None
                if nxt is not None:
                    closed = True                        # chain came back to its start
                break
            through.append((branches[b][out_end], sum(_length(p) for p in parts)))
            b, e = nxt
        pts = _dedupe(np.vstack(parts))
        arms.append({"pts": pts, "start": start_node, "end": end_node,
                     "through": through, "closed": closed})
    return arms


# ------------------------------------------------------------------ 6. measure arms
def _extend_open_end(pts: np.ndarray, poly: np.ndarray, width: float) -> np.ndarray:
    """Extend the polyline's last point along its tangent to the polygon edge."""
    cum = _cumlen(pts)
    back = _at(pts, cum, cum[-1] - width)
    d = _unit(pts[-1] - back)
    if d is None:
        return pts
    s = _ray_hits(poly, pts[-1], d)
    s = s[s > _EPS]
    return np.vstack([pts, pts[-1] + s.min() * d]) if len(s) else pts


def _free_intervals(length: float, blocked: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """[0, length] minus the blocked intervals."""
    free, pos = [], 0.0
    for lo, hi in sorted(blocked):
        if lo > pos:
            free.append((pos, min(lo, length)))
        pos = max(pos, hi)
        if pos >= length:
            break
    if pos < length:
        free.append((pos, length))
    return [(a, b) for a, b in free if b - a > _EPS]


def _stations(free: list[tuple[float, float]], k: int) -> list[float]:
    """k arc-length positions spread evenly over the free intervals."""
    total = sum(b - a for a, b in free)
    out = []
    for i in range(k):
        t = (i + 0.5) * total / k
        for a, b in free:
            if t <= b - a:
                out.append(a + t)
                break
            t -= b - a
    return out


def _stats(values: list[float]) -> dict | None:
    if not values:
        return None
    v = np.array(values)
    return {"min": round(float(v.min()), Settings.out_decimals), "mean": round(float(v.mean()), Settings.out_decimals),
            "max": round(float(v.max()), Settings.out_decimals), "n": int(len(v))}


def analyse_gap(
    poly_mm: np.ndarray, n: int, mm_to_px: Callable[[np.ndarray], np.ndarray]
) -> dict:
    """Arms + junctions of one gap polygon (mm), with `n` cross-sections shared by the arms.

    mm_to_px maps mm points (N, 2) to image pixels; used for image-relative orientation.

    Returns {"width_mm", "junctions": [...], "arms": [...]}; see module docstring.
    """
    S = Settings
    poly = np.asarray(poly_mm, dtype=np.float64).reshape(-1, 2)
    m = _Mask(poly)
    nodes, branches, width = _skeleton_graph(m)
    if not branches or width <= _EPS:
        return {"width_mm": 0.0, "junctions": [], "arms": []}
    _prune(nodes, branches, width)
    _split_corners(nodes, branches, m, width)

    def px_angle(c_mm: np.ndarray, d_mm: np.ndarray) -> float:
        """Angle (deg, 0..90) of a mm direction at c, measured in image pixels."""
        a, b = mm_to_px(np.array([c_mm, c_mm + d_mm * width]))
        v = b - a
        return float(np.degrees(np.arctan2(abs(v[1]), abs(v[0]))))

    def axis_px(c_mm, d_mm) -> bool:
        ang = px_angle(c_mm, d_mm)
        return ang <= S.gap_axis_deg or ang >= 90.0 - S.gap_axis_deg

    links = _pair_through(nodes, branches, width, axis_px)
    arms = _build_arms(nodes, branches, links)

    # junction ids shown to the user: 1..k over junctions and corners
    jid = {nid: k for k, nid in enumerate(
        (nid for nid, nd in nodes.items() if nd["kind"] in ("junction", "corner")), 1)}

    # geometry per arm: open ends extended to the polygon edge, blocked zones, usable length
    for arm in arms:
        pts = arm["pts"]
        shift = 0.0
        if not arm["closed"]:
            if arm["start"] is not None and nodes[arm["start"]]["kind"] == "end":
                ext = _extend_open_end(pts[::-1], poly, width)[::-1]
                shift = _length(ext[:len(ext) - len(pts) + 1])
                pts = ext
            if arm["end"] is not None and nodes[arm["end"]]["kind"] == "end":
                pts = _extend_open_end(pts, poly, width)
        pts = _resample(pts, width / S.gap_resample_per_width)
        arm["pts"] = pts
        cum = _cumlen(pts)
        length = float(cum[-1])
        step = width / S.gap_resample_per_width
        blocked = []

        def zone(centre, r):
            """Arc-length range of this arm within straight-line distance r of centre
            (arc length alone under-counts where the centre line dips into a junction)."""
            near = np.nonzero(np.linalg.norm(pts - centre, axis=1) < r)[0]
            if len(near):
                blocked.append((cum[near.min()] - step, cum[near.max()] + step))

        for key, at in (("start", 0.0), ("end", length)):
            nid = arm[key]
            if arm["closed"] or nid is None:
                continue
            if nodes[nid]["kind"] == "end":
                pad = S.gap_end_pad * width
                blocked.append((at - pad, at + pad))
            else:
                zone(nodes[nid]["centre"], _radius(nodes[nid], width))
        arm["through"] = [(nid, s + shift) for nid, s in arm["through"]]
        for nid, _ in arm["through"]:
            zone(nodes[nid]["centre"], _radius(nodes[nid], width))
        arm.update(cum=cum, length=length, free=_free_intervals(length, blocked))

    usable = [sum(b - a for a, b in arm["free"]) for arm in arms]
    total = sum(usable) or 1.0
    half_t = S.gap_corner_window * width / 2.0
    out_arms = []
    for k, (arm, u) in enumerate(zip(arms, usable), 1):
        pts, cum, length = arm["pts"], arm["cum"], arm["length"]
        n_arm = max(int(round(n * u / total)), 1) if u > _EPS else 0
        cuts = sorted(s for _, s in arm["through"])
        sections = []
        for s in _stations(arm["free"], n_arm):
            c = _at(pts, cum, s)
            t = _unit(_at(pts, cum, s + half_t) - _at(pts, cum, s - half_t))
            if t is None:
                continue
            nrm = np.array([-t[1], t[0]])
            hits = _ray_hits(poly, c, nrm)
            pos, neg = hits[hits > _EPS], hits[hits < -_EPS]
            if not len(pos) or not len(neg):
                continue
            s_hi, s_lo = pos.min(), neg.max()             # nearest edge on each side
            w = float(s_hi - s_lo)
            if w > S.gap_max_width_ratio * 2.0 * max(m.half_width(c), _EPS):
                continue                                  # ray escaped through a notch
            seg = int(np.searchsorted(cuts, s))
            sections.append((c + s_lo * nrm, c + s_hi * nrm, w, seg))

        # orientation: curved if the tangent turns a lot (only where the arm is measured, so
        # the bend inside an L / junction zone doesn't count), else by the chord in px
        tang = []
        for s in np.arange(0.0, length + _EPS, width):
            if not any(a <= s <= b for a, b in arm["free"]):
                continue
            t = _unit(_at(pts, cum, s + half_t) - _at(pts, cum, s - half_t))
            if t is not None:
                tang.append(np.arctan2(t[1], t[0]))
        turn = float(np.degrees(np.ptp(np.unwrap(tang)))) if len(tang) > 1 else 0.0
        if arm["closed"] or turn > S.gap_curved_deg:
            orientation = "curved"
        else:
            ang = px_angle(pts[0], _unit(pts[-1] - pts[0]) if _unit(pts[-1] - pts[0]) is not None
                           else np.array([1.0, 0.0]))
            orientation = ("horizontal" if ang <= S.gap_axis_deg else
                           "vertical" if ang >= 90.0 - S.gap_axis_deg else "diagonal")

        # per-side stats: segments between the junctions the arm runs through
        through_ids = [jid[nid] for nid, _ in sorted(arm["through"], key=lambda x: x[1])]
        bounds = ([jid.get(arm["start"], "open") if arm["start"] is not None else "open"]
                  + through_ids
                  + [jid.get(arm["end"], "open") if arm["end"] is not None else "open"])
        segments = [{"from": bounds[i], "to": bounds[i + 1],
                     "gap_mm": _stats([w for _, _, w, sg in sections if sg == i])}
                    for i in range(len(bounds) - 1)]

        out_arms.append({
            "id": k,
            "orientation": orientation,
            "closed": bool(arm["closed"]),
            "length_mm": round(length, Settings.out_decimals),
            "ends": [bounds[0], bounds[-1]],
            "through": through_ids,
            "polyline_mm": pts,
            "sections": sections,
            "segments": segments,
            "gap_mm": _stats([w for _, _, w, _ in sections]),
        })

    junctions = [{"id": jid[nid], "type": nd["type"], "degree": nd["degree"],
                  "centre_mm": nd["centre"], "radius_mm": _radius(nd, width)}
                 for nid, nd in nodes.items() if nid in jid]
    return {"width_mm": width, "junctions": junctions, "arms": out_arms}
