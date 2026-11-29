"""Split a gap polygon into arms and junctions, then measure every arm.

All geometry is in IMAGE PIXELS on the exact annotation polygon, so every section end
point lies on the drawn polygon edge. Only the two end points of each section are mapped
to the marker plane (mm), with the same px -> mm mapping as the manual two-point tool.
Pipeline (see analyse_gap):

1. raster: rasterise the polygon into a mask; distance transform = local half-width
2. skeleton (1 px centre line) -> graph of open ends, junctions and branches
3. prune spurs (short side branches left by thinning at corners / ragged edges)
4. split branches at sharp turns (L corners); gentle curves stay one arm
5. pair branches that continue straight through a junction -> one arm
6. centre line: re-centre every arm point midway between the exact polygon edges
7. per arm: end-to-end length, orientation, stations outside junction zones, and at each
   station two points: the nearest polygon edge on each side along the marker-plane
   perpendicular (so a section never reaches into another arm); the line between them is
   the section, its length in mm the gap width
"""
from typing import Callable

import cv2 as cv
import numpy as np

from viewer.sections.settings import Settings as S

# 8-neighbourhood as (dy, dx), in ring order (N, NE, E, SE, S, SW, W, NW)
_RING = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
_EPS = 1e-9

RESAMPLE_PER_WIDTH = 4    # centre-line points per gap width
SPUR_FACTOR = 1.5         # open branch shorter than this × width = thinning artefact
CORNER_WINDOW = 3.0       # × width; direction window before/after a point (corners, tangents)
AXIS_DEG = 15.0           # deg; within this of image axes = horizontal / vertical / "+"
MAX_WIDTH_RATIO = 2.0     # drop a section wider than this × local mask width
MASK_MIN_WIDTH_PX = 4     # px; warn when the gap is thinner than this in the mask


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
    """Image-px polygon rasterised into a (re-scaled) mask; mask <-> image px + distance transform."""

    def __init__(self, poly: np.ndarray):
        p32 = poly.astype(np.float32).reshape(-1, 1, 2)
        area, perim = abs(cv.contourArea(p32)), cv.arcLength(p32, True)
        self.w0 = 2.0 * area / perim if perim > _EPS else 0.0          # rough gap width, image px
        lo, hi = poly.min(axis=0), poly.max(axis=0)
        span = float(max(hi - lo))
        margin = 4                       # px; empty border around the polygon in the mask
        res = np.clip(12 / max(self.w0, _EPS),       # 12 mask px across the gap
                      0.25, 4.0)    # mask px per image px clamp (4.0 upsamples thin gaps)
        # 4000 px = mask side cap (float distance transform <= 64 MB)
        res = min(res, (4000 - 2 * margin) / max(span, _EPS))
        self.res = float(res)                                           # mask px per image px
        if self.w0 * self.res < MASK_MIN_WIDTH_PX:
            print(f"warning: gap only {self.w0 * self.res:.1f} px wide in the mask "
                  f"(< {MASK_MIN_WIDTH_PX}); arms/junctions may be unreliable")
        self.origin = lo - margin / self.res
        size = np.ceil((hi - lo) * self.res).astype(int) + 2 * margin + 1
        self.mask = np.zeros((size[1], size[0]), np.uint8)
        shift = 4                       # fillPoly sub-pixel bits (vertices at 1/16 px)
        pts = np.round(self.to_mask(poly) * (1 << shift)).astype(np.int32)
        cv.fillPoly(self.mask, [pts], 255, cv.LINE_8, shift)
        self.dt = cv.distanceTransform(self.mask, cv.DIST_L2, cv.DIST_MASK_PRECISE)

    def to_mask(self, xy: np.ndarray) -> np.ndarray:
        return (np.asarray(xy, dtype=np.float64) - self.origin) * self.res

    def to_img(self, xy: np.ndarray) -> np.ndarray:
        return self.origin + np.asarray(xy, dtype=np.float64) / self.res

    def half_width(self, xy: np.ndarray) -> float:
        """Distance (image px) from a point to the nearest gap edge (half the local width)."""
        x, y = np.round(self.to_mask(xy)).astype(int)
        h, w = self.dt.shape
        return float(self.dt[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]) / self.res


# ------------------------------------------------------------------ 2. skeleton graph
def _skeleton_graph(m: _Mask) -> tuple[dict, dict, float]:
    """Thin the mask and turn the centre line into nodes + branches (in image px).

    nodes:    id -> {"kind": "end" | "junction", "centre": px, "half": px}
    branches: id -> {"pts": (N, 2) px incl. node centres, "a": node, "b": node, "closed"}
    Returns (nodes, branches, reference gap width in image px).
    """
    # Guo-Hall centre line (Zhang-Suen erases anti-diagonal arms, e.g. one stroke of an X)
    sk = cv.ximgproc.thinning(m.mask, thinningType=cv.ximgproc.THINNING_GUOHALL)
    ys, xs = np.nonzero(sk)
    P = set(zip(ys.tolist(), xs.tolist()))
    if not P:
        return {}, {}, m.w0
    width = 2.0 * float(np.median(m.dt[ys, xs])) / m.res               # typical gap width, px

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

    def img(p):                                                         # (y, x) mask -> image px
        return m.to_img([p[1], p[0]])

    # node pixels: line ends (1 neighbour) and junctions. A junction is a blob of pixels
    # with >= 3 neighbours from which >= 3 separate lines leave; blobs with only 2 exits
    # are just staircase steps of a thin line and stay ordinary line pixels.
    node_of, nodes = {}, {}
    for p in P:
        if len(nbrs(p)) == 1:
            nid = len(nodes)
            nodes[nid] = {"kind": "end", "centre": img(p), "half": m.dt[p] / m.res, "px": [p]}
            node_of[p] = nid
    busy = {p for p in P if p not in node_of and len(nbrs(p)) >= 3}
    for cluster in clusters(busy):
        members = set(cluster)
        exits = {r for q in cluster for r in nbrs(q) if r not in members}
        if len(clusters(exits)) < 3:
            continue
        nid = len(nodes)
        nodes[nid] = {"kind": "junction",
                      "centre": np.mean([img(q) for q in cluster], axis=0),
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
        pts = [img(q) for q in path]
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
        elif _length(np.array([img(q) for q in path])) >= SPUR_FACTOR * width:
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
    spur = SPUR_FACTOR * width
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
    step = width / RESAMPLE_PER_WIDTH
    half = max(int(round(1.0 * width / step)), 1)   # smoothing half-window: 1.0 × width
    win = max(int(round(CORNER_WINDOW * width / step)), 1)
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
        cuts = [i for i in idx if ang[i] > 35.0 and  # deg; sharper turn splits an arm (L corner)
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
    """No-measure zone around a junction / corner, image px."""
    return nd["half"] + 1.0 * width     # + 1.0 × width pad (no sections inside)


def _leaving_dir(pts: np.ndarray, r: float, width: float) -> np.ndarray | None:
    """Direction of a branch leaving its first point, fitted just outside the junction zone."""
    cum = _cumlen(pts)
    a = min(r, cum[-1] / 2)
    b = min(r + CORNER_WINDOW * width, cum[-1])
    d = _unit(_at(pts, cum, b) - _at(pts, cum, a))
    return d if d is not None else _unit(pts[-1] - pts[0])


def _axis_angle(d: np.ndarray) -> float:
    """Angle (deg, 0..90) of an image direction to the x axis."""
    return float(np.degrees(np.arctan2(abs(d[1]), abs(d[0]))))


def _on_axis(d: np.ndarray) -> bool:
    ang = _axis_angle(d)
    return ang <= AXIS_DEG or ang >= 90.0 - AXIS_DEG


def _pair_through(nodes: dict, branches: dict, width: float) -> dict:
    """Pair branches that continue straight through each junction; set junction types.

    Returns links: (branch, end) -> (branch, end) for every straight-through pair.
    """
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
                if dev <= 20.0:  # deg; max deviation to continue straight through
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
            on_axis = all(d is not None and _on_axis(d) for d in dirs)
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
    return {"min": round(float(v.min()), S.out_decimals), "mean": round(float(v.mean()), S.out_decimals),
            "max": round(float(v.max()), S.out_decimals), "n": int(len(v))}


def _edges(poly: np.ndarray, c: np.ndarray, d: np.ndarray) -> tuple[float, float] | None:
    """Nearest polygon edge on each side of c along d: (s_lo < 0, s_hi > 0), or None."""
    hits = _ray_hits(poly, c, d)
    pos, neg = hits[hits > _EPS], hits[hits < -_EPS]
    if not len(pos) or not len(neg):
        return None
    return float(neg.max()), float(pos.min())


def _recentre(pts: np.ndarray, poly: np.ndarray, m: _Mask, width: float, closed: bool,
              fixed: list[tuple[np.ndarray, float]]) -> np.ndarray:
    """Move every centre-line point midway between the polygon edges across the line.

    The skeleton comes from a re-scaled mask and is smoothed, so it can sit off the middle;
    this puts it on the exact polygon's centre. Points inside a junction / corner zone
    (`fixed`: [(centre, radius)]) or where the cross ray escapes through a notch keep
    their place. Repeated twice (tangents follow the new line).
    """
    step = width / RESAMPLE_PER_WIDTH
    half_t = CORNER_WINDOW * width / 2.0
    keep = np.zeros(len(pts), bool)
    for c, r in fixed:
        keep |= np.linalg.norm(pts - c, axis=1) < r
    for _ in range(2):                     # re-centre passes
        cum = _cumlen(pts)
        new = pts.copy()
        for i, c in enumerate(pts):
            if keep[i]:
                continue
            t = _unit(_at(pts, cum, cum[i] + half_t) - _at(pts, cum, cum[i] - half_t))
            if t is None:
                continue
            nrm = np.array([-t[1], t[0]])
            e = _edges(poly, c, nrm)
            if e is None or e[1] - e[0] > MAX_WIDTH_RATIO * 2.0 * max(m.half_width(c), _EPS):
                continue
            new[i] = c + 0.5 * (e[0] + e[1]) * nrm
        # smoothing half-window after each pass: 0.5 × width
        pts = _smooth(new, max(int(round(0.5 * width / step)), 1), closed)
    return pts


def analyse_gap(
    poly_px: np.ndarray, n: int,
    px_to_mm: Callable[[np.ndarray], np.ndarray],
    mm_to_px: Callable[[np.ndarray], np.ndarray],
) -> dict:
    """Arms + junctions of one gap polygon (image px), with `n` sections shared by the arms.

    px_to_mm / mm_to_px map (N, 2) points between raw image pixels and the marker plane.
    Section end points and centre lines are in image px; widths and lengths in mm.

    Returns {"width_mm", "junctions": [...], "arms": [...]}; see module docstring.
    """
    poly = np.asarray(poly_px, dtype=np.float64).reshape(-1, 2)
    m = _Mask(poly)
    nodes, branches, width = _skeleton_graph(m)
    if not branches or width <= _EPS:
        return {"width_mm": 0.0, "junctions": [], "arms": []}
    _prune(nodes, branches, width)
    _split_corners(nodes, branches, m, width)
    links = _pair_through(nodes, branches, width)
    arms = _build_arms(nodes, branches, links)

    def to_mm_len(a: np.ndarray, b: np.ndarray) -> float:
        p = px_to_mm(np.array([a, b]))
        return float(np.linalg.norm(p[1] - p[0]))

    # junction ids shown to the user: 1..k over junctions and corners
    jid = {nid: k for k, nid in enumerate(
        (nid for nid, nd in nodes.items() if nd["kind"] in ("junction", "corner")), 1)}
    zones = [(nodes[nid]["centre"], _radius(nodes[nid], width)) for nid in jid]
    step = width / RESAMPLE_PER_WIDTH

    # per arm: centre line re-centred on the exact polygon, open ends extended to the
    # polygon edge, junction positions along the arm, blocked zones, usable length
    for arm in arms:
        pts = _resample(arm["pts"], step)
        pts = _recentre(pts, poly, m, width, arm["closed"], zones)
        if not arm["closed"]:
            if arm["start"] is not None and nodes[arm["start"]]["kind"] == "end":
                pts = _extend_open_end(pts[::-1], poly, width)[::-1]
            if arm["end"] is not None and nodes[arm["end"]]["kind"] == "end":
                pts = _extend_open_end(pts, poly, width)
        pts = _resample(pts, step)
        arm["pts"] = pts
        cum = _cumlen(pts)
        length = float(cum[-1])
        # where the arm passes each through-junction: closest centre-line point
        arm["through"] = [(nid, float(cum[np.argmin(np.linalg.norm(pts - nodes[nid]["centre"], axis=1))]))
                          for nid, _ in arm["through"]]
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
                pad = 0.5 * width                  # kept free at open arm ends
                blocked.append((at - pad, at + pad))
            else:
                zone(nodes[nid]["centre"], _radius(nodes[nid], width))
        for nid, _ in arm["through"]:
            zone(nodes[nid]["centre"], _radius(nodes[nid], width))
        arm.update(cum=cum, length=length, free=_free_intervals(length, blocked))

    usable = [sum(b - a for a, b in arm["free"]) for arm in arms]
    total = sum(usable) or 1.0
    half_t = CORNER_WINDOW * width / 2.0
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
            # the two points: perpendicular to the arm ON THE MARKER PLANE (real world),
            # drawn as its image direction, cast to the nearest polygon edge on each side
            a_mm, b_mm = px_to_mm(np.array([c, c + t * width]))
            t_mm = _unit(b_mm - a_mm)
            if t_mm is None:
                continue
            n_mm = np.array([-t_mm[1], t_mm[0]]) * float(np.linalg.norm(b_mm - a_mm))
            q0, q1 = mm_to_px(np.array([a_mm, a_mm + n_mm]))
            nrm = _unit(q1 - q0)
            if nrm is None:
                continue
            e = _edges(poly, c, nrm)
            if e is None:
                continue
            s_lo, s_hi = e
            if s_hi - s_lo > MAX_WIDTH_RATIO * 2.0 * max(m.half_width(c), _EPS):
                continue                                  # ray escaped through a notch
            p1, p2 = c + s_lo * nrm, c + s_hi * nrm
            p1_mm, p2_mm = px_to_mm(np.array([p1, p2]))
            w = float(np.linalg.norm(p2_mm - p1_mm))
            seg = int(np.searchsorted(cuts, s))
            sections.append({"p1_px": p1, "p2_px": p2, "p1_mm": p1_mm, "p2_mm": p2_mm,
                             "gap_mm": w, "segment": seg})

        # orientation: curved if the tangent turns a lot (only where the arm is measured, so
        # the bend inside an L / junction zone doesn't count), else by the image chord
        tang = []
        for s in np.arange(0.0, length + _EPS, width):
            if not any(a <= s <= b for a, b in arm["free"]):
                continue
            t = _unit(_at(pts, cum, s + half_t) - _at(pts, cum, s - half_t))
            if t is not None:
                tang.append(np.arctan2(t[1], t[0]))
        turn = float(np.degrees(np.ptp(np.unwrap(tang)))) if len(tang) > 1 else 0.0
        chord = _unit(pts[-1] - pts[0])
        if arm["closed"] or turn > 20.0 or chord is None:   # deg; total turning above = curved
            orientation = "curved"
        else:
            ang = _axis_angle(chord)
            orientation = ("horizontal" if ang <= AXIS_DEG else
                           "vertical" if ang >= 90.0 - AXIS_DEG else "diagonal")

        # per-side stats: segments between the junctions the arm runs through
        through_ids = [jid[nid] for nid, _ in sorted(arm["through"], key=lambda x: x[1])]
        bounds = ([jid.get(arm["start"], "open") if arm["start"] is not None else "open"]
                  + through_ids
                  + [jid.get(arm["end"], "open") if arm["end"] is not None else "open"])
        segments = [{"from": bounds[i], "to": bounds[i + 1],
                     "gap_mm": _stats([sc["gap_mm"] for sc in sections if sc["segment"] == i])}
                    for i in range(len(bounds) - 1)]

        out_arms.append({
            "id": k,
            "orientation": orientation,
            "closed": bool(arm["closed"]),
            "length_mm": round(_length(px_to_mm(pts)), S.out_decimals),
            "ends": [bounds[0], bounds[-1]],
            "through": through_ids,
            "polyline_px": pts,
            "sections": sections,
            "segments": segments,
            "gap_mm": _stats([sc["gap_mm"] for sc in sections]),
        })

    junctions = []
    for nid, k in jid.items():
        nd = nodes[nid]
        r = _radius(nd, width)
        junctions.append({"id": k, "type": nd["type"], "degree": nd["degree"],
                          "centre_px": nd["centre"], "radius_px": r,
                          "centre_mm": px_to_mm(np.array([nd["centre"]]))[0],
                          "radius_mm": to_mm_len(nd["centre"], nd["centre"] + [r, 0.0])})
    centre = poly.mean(axis=0)
    return {"width_mm": to_mm_len(centre, centre + [width, 0.0]),
            "junctions": junctions, "arms": out_arms}
