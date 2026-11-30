"""Split a gap network (one or more touching polygons) into arms and junctions, then
measure every arm.

All geometry is in IMAGE PIXELS on the exact annotation polygons, so every section end
point lies on a drawn polygon edge. Directions and widths are taken on the marker plane
(mm), with the same px -> mm mapping as the manual two-point tool.
Pipeline (see analyse_gap):

1. raster: rasterise all polygons into one mask; distance transform = local half-width
2. skeleton (1 px centre line) -> graph of open ends, junctions and branches
3. prune spurs (short side branches left by thinning at corners / ragged edges) and
   merge junction nodes a short branch apart (offset arms meeting at one junction)
4. split branches at sharp turns (L corners); gentle curves stay one arm
5. pair branches that continue in the same direction through a junction -> one arm,
   even when their centre lines are offset (different widths on each side)
6. centre line: re-centre every arm point midway between the network's outer edges
7. per arm: candidate stations all along the centre line; at each, the two outer edges
   across the arm, the gap direction = bisector of their directions (marker plane), and
   the section perpendicular to it. Kept only if both edges belong to this arm (roughly
   parallel, not a junction mouth or a rounded corner); n sections spread over the kept
   runs, so measuring goes right up to every junction mouth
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
SAME_DIR_DEG = 20.0       # deg; arms continuing through a junction / H through-arms
EDGE_PARALLEL_DEG = 8.0   # deg; max angle between the two edges a section ends on
WIDTH_JUMP = 0.15         # drop a section this far (× median) from its neighbours' width
JUNCTION_MERGE = 1.5      # × width; junction nodes closer along a branch are one junction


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


def _ray_hits(poly: np.ndarray, c: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where the line c + s*d crosses the polygon's edges (exact): (s, edge index)."""
    a = poly
    e = np.roll(poly, -1, axis=0) - a
    rhs = a - c
    det = e[:, 0] * d[1] - d[0] * e[:, 1]
    ok = np.abs(det) > _EPS
    det = np.where(ok, det, 1.0)
    s = (e[:, 0] * rhs[:, 1] - rhs[:, 0] * e[:, 1]) / det
    u = (d[0] * rhs[:, 1] - d[1] * rhs[:, 0]) / det
    hit = ok & (u >= 0.0) & (u < 1.0)
    return s[hit], np.nonzero(hit)[0]


def _union_edges(polys: list[np.ndarray], c: np.ndarray, d: np.ndarray
                 ) -> tuple[float, float, np.ndarray, np.ndarray] | None:
    """Outer edges of the polygon union on each side of c along d.

    Each polygon gives inside intervals of the line c + s*d; overlapping intervals of
    different polygons merge, so an edge shared by two polygons (inside the union) is
    never an end. Returns (s_lo < 0, s_hi > 0, unit direction of the edge hit at s_lo,
    same at s_hi), or None if c is not inside the union.
    """
    ivs = []
    for poly in polys:
        s, idx = _ray_hits(poly, c, d)
        order = np.argsort(s)
        s, idx = s[order], idx[order]
        for k in range(0, len(s) - 1, 2):                 # even-odd: inside between pairs
            ivs.append((s[k], s[k + 1], poly, idx[k], idx[k + 1]))
    merged = []
    for lo, hi, poly, i_lo, i_hi in sorted(ivs, key=lambda v: v[0]):
        if merged and lo <= merged[-1][1] + _EPS:
            if hi > merged[-1][1]:
                merged[-1][1], merged[-1][3] = hi, (poly, i_hi)
        else:
            merged.append([lo, hi, (poly, i_lo), (poly, i_hi)])

    def edge_dir(hit):
        poly, i = hit
        return _unit(poly[(i + 1) % len(poly)] - poly[i])

    for lo, hi, h_lo, h_hi in merged:
        if lo < -_EPS and hi > _EPS:
            d_lo, d_hi = edge_dir(h_lo), edge_dir(h_hi)
            if d_lo is None or d_hi is None:
                return None
            return float(lo), float(hi), d_lo, d_hi
    return None


# ------------------------------------------------------------------ 1. mask
class _Mask:
    """Image-px polygons rasterised into one (re-scaled) mask; mask <-> image px + distance transform."""

    def __init__(self, polys: list[np.ndarray]):
        p32 = [p.astype(np.float32).reshape(-1, 1, 2) for p in polys]
        area = sum(abs(cv.contourArea(p)) for p in p32)
        perim = sum(cv.arcLength(p, True) for p in p32)
        self.w0 = 2.0 * area / perim if perim > _EPS else 0.0          # rough gap width, image px
        allp = np.vstack(polys)
        lo, hi = allp.min(axis=0), allp.max(axis=0)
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
        for poly in polys:              # one by one: overlapping polygons stay filled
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


def _merge_junctions(nodes: dict, branches: dict, width: float) -> None:
    """Junction nodes linked by a branch shorter than JUNCTION_MERGE × width are one junction.

    Two arms in the same direction with offset centre lines (different widths on each
    side of a T) make the skeleton fork into two nearby nodes; they are one meeting point.
    """
    limit = JUNCTION_MERGE * width
    changed = True
    while changed:
        changed = False
        for bid in list(branches):
            br = branches[bid]
            a, b = br["a"], br["b"]
            if (br["closed"] or a is None or b is None
                    or nodes[a]["kind"] != "junction" or nodes[b]["kind"] != "junction"
                    or _length(br["pts"]) >= limit):
                continue
            del branches[bid]
            if a != b:                                   # fold node b into node a
                na, nb = nodes[a], nodes.pop(b)
                na["centre"] = 0.5 * (na["centre"] + nb["centre"])
                na["half"] = max(na["half"], nb["half"])
                for other in branches.values():
                    for key, idx in (("a", 0), ("b", -1)):
                        if other[key] == b:
                            other[key] = a
                        if other[key] == a:
                            other["pts"][idx] = na["centre"]
            changed = True
            break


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
                if dev <= SAME_DIR_DEG:   # same direction = continues through (may be offset)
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
def _extend_open_end(pts: np.ndarray, polys: list[np.ndarray], width: float) -> np.ndarray:
    """Extend the polyline's last point along its tangent to the network's outer edge."""
    cum = _cumlen(pts)
    back = _at(pts, cum, cum[-1] - width)
    d = _unit(pts[-1] - back)
    if d is None:
        return pts
    e = _union_edges(polys, pts[-1], d)
    return np.vstack([pts, pts[-1] + e[1] * d]) if e is not None else pts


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


def _stats(values: list[float]) -> dict | None:
    if not values:
        return None
    v = np.array(values)
    return {"min": round(float(v.min()), S.out_decimals), "mean": round(float(v.mean()), S.out_decimals),
            "max": round(float(v.max()), S.out_decimals), "n": int(len(v))}


def _recentre(pts: np.ndarray, polys: list[np.ndarray], m: _Mask, width: float, closed: bool,
              fixed: list[tuple[np.ndarray, float]]) -> np.ndarray:
    """Move every centre-line point midway between the outer edges across the line.

    The skeleton comes from a re-scaled mask and is smoothed, so it can sit off the middle;
    this puts it on the exact polygons' centre. Points inside a junction / corner zone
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
            e = _union_edges(polys, c, nrm)
            if e is None or e[1] - e[0] > MAX_WIDTH_RATIO * 2.0 * max(m.half_width(c), _EPS):
                continue
            new[i] = c + 0.5 * (e[0] + e[1]) * nrm
        # smoothing half-window after each pass: 0.5 × width
        pts = _smooth(new, max(int(round(0.5 * width / step)), 1), closed)
    return pts


def _section(polys: list[np.ndarray], c: np.ndarray, t: np.ndarray, width: float,
             max_w: float, px_to_mm) -> dict | None:
    """Section through station c of an arm with centre-line tangent t (image px).

    1. cast across the centre line to the outer edge on each side
    2. gap direction = bisector of the two edge directions on the marker plane; the
       section is perpendicular to it (real-world 90°), cast again from c. The image
       direction comes from the local derivative of px_to_mm at c (the inverse mapping
       drifts by up to ~100 px in the image corners, where the lens model extrapolates)
    3. kept only if both edges run the same way (within EDGE_PARALLEL_DEG): an edge
       across the arm means the cast left the arm (junction mouth, rounded corner)
    """
    def mm_dir(p, d):                       # local image direction d at p -> marker plane
        a, b = px_to_mm(np.array([p, p + d * width]))
        return _unit(b - a)

    def edges_along(nrm):
        e = _union_edges(polys, c, nrm)
        if e is None or e[1] - e[0] > max_w:
            return None
        lo, hi, d_lo, d_hi = e
        u1, u2 = mm_dir(c + lo * nrm, d_lo), mm_dir(c + hi * nrm, d_hi)
        if u1 is None or u2 is None:
            return None
        if np.dot(u1, u2) < 0:
            u2 = -u2
        if _angle_deg(u1, u2) > EDGE_PARALLEL_DEG:
            return None
        return lo, hi, _unit(u1 + u2)

    first = edges_along(np.array([-t[1], t[0]]))
    if first is None:
        return None
    gap_dir = first[2]
    c0, cx, cy = px_to_mm(np.array([c, c + [1.0, 0.0], c + [0.0, 1.0]]))
    jac = np.column_stack([cx - c0, cy - c0])            # mm per image px at c
    if abs(np.linalg.det(jac)) < _EPS:
        return None
    nrm = _unit(np.linalg.solve(jac, np.array([-gap_dir[1], gap_dir[0]])))
    if nrm is None:
        return None
    second = edges_along(nrm)
    if second is None:
        return None
    lo, hi, gap_dir = second
    p1, p2 = c + lo * nrm, c + hi * nrm
    p1_mm, p2_mm = px_to_mm(np.array([p1, p2]))
    return {"p1_px": p1, "p2_px": p2, "p1_mm": p1_mm, "p2_mm": p2_mm,
            "gap_mm": float(np.linalg.norm(p2_mm - p1_mm)), "dir_mm": gap_dir}


def _pick(valid: list[tuple[int, float, dict]], n: int, width: float) -> list[tuple[int, float, dict]]:
    """n of the valid (index, arc length px, section) candidates, spread over their runs.

    A run = candidates with no hole longer than one width (a junction mouth splits an
    arm into runs). Each run gets its share of n by length and always keeps its first
    and last candidate, so the measurement reaches both ends of every run.
    """
    if not valid or n < 1:
        return []
    runs, cur = [], [valid[0]]
    for v in valid[1:]:
        if v[1] - cur[-1][1] > width:
            runs.append(cur)
            cur = []
        cur.append(v)
    runs.append(cur)
    lens = [r[-1][1] - r[0][1] for r in runs]
    total = sum(lens) or 1.0
    out = []
    for r, ln in zip(runs, lens):
        k = min(len(r), max(int(round(n * ln / total)), 1))
        idx = sorted({int(round(x)) for x in np.linspace(0, len(r) - 1, k)}) if k > 1 else [len(r) // 2]
        out += [r[i] for i in idx]
    return out


def _network_shape(junctions: list[dict], arms: list[dict]) -> str:
    """One word for the whole network: "line", the single junction type, "H", or "mixed".

    H = two T junctions joined by one arm (the crossbar ends at both) whose through-arms
    run the same way (within SAME_DIR_DEG).
    """
    if not junctions:
        return "line"
    if len(junctions) == 1:
        return junctions[0]["type"]
    if len(junctions) == 2 and all(j["type"] == "T" for j in junctions):
        ids = {j["id"] for j in junctions}
        crossbar = any(set(a["ends"]) == ids for a in arms)
        through = [a for j in junctions for a in arms if j["id"] in a["through"]]
        if crossbar and len(through) == 2 and through[0]["id"] != through[1]["id"]:
            d = [_unit(a["polyline_px"][-1] - a["polyline_px"][0]) for a in through]
            if all(v is not None for v in d) and min(_angle_deg(d[0], d[1]),
                                                       180.0 - _angle_deg(d[0], d[1])) <= SAME_DIR_DEG:
                return "H"
    types = {j["type"] for j in junctions}
    return f"{types.pop()}x{len(junctions)}" if len(types) == 1 else "mixed"


def analyse_gap(
    polys_px: list[np.ndarray], n: int,
    px_to_mm: Callable[[np.ndarray], np.ndarray],
    first_arm: int = 1, first_junction: int = 1,
    trusted: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict:
    """Arms + junctions of one gap network (touching polygons, image px), n sections per arm.

    px_to_mm maps (N, 2) raw image pixels to the marker plane (mm).
    Section end points and centre lines are in image px; widths and lengths in mm.
    Arm / junction ids start at first_arm / first_junction (unique over an image) and run
    top to bottom, then left to right.
    trusted: (N, 2) px -> bool array, False where the lens model can't be trusted; a section
    with an end-point there gets "outside_calibration" and is left out of the stats.

    Returns {"width_mm", "shape", "junctions": [...], "arms": [...]}; see module docstring.
    """
    polys = [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in polys_px]
    m = _Mask(polys)
    nodes, branches, width = _skeleton_graph(m)
    if not branches or width <= _EPS:
        return {"width_mm": 0.0, "shape": "none", "junctions": [], "arms": []}
    _prune(nodes, branches, width)
    _merge_junctions(nodes, branches, width)
    _prune(nodes, branches, width)                       # heal nodes the merge left with 2
    _split_corners(nodes, branches, m, width)
    links = _pair_through(nodes, branches, width)
    arms = _build_arms(nodes, branches, links)

    def to_mm_len(a: np.ndarray, b: np.ndarray) -> float:
        p = px_to_mm(np.array([a, b]))
        return float(np.linalg.norm(p[1] - p[0]))

    # junction ids shown to the user: over junctions and corners, top to bottom, left to right
    jid = {nid: k for k, nid in enumerate(sorted(
        (nid for nid, nd in nodes.items() if nd["kind"] in ("junction", "corner")),
        key=lambda nid: (nodes[nid]["centre"][1], nodes[nid]["centre"][0])), first_junction)}
    zones = [(nodes[nid]["centre"], _radius(nodes[nid], width)) for nid in jid]
    step = width / RESAMPLE_PER_WIDTH
    half_t = CORNER_WINDOW * width / 2.0

    # per arm: centre line re-centred on the exact polygons, open ends extended to the
    # outer edge, junction positions along the arm; `free` (outside junction zones) is
    # only used for the orientation, sections are tried everywhere
    for arm in arms:
        pts = arm["pts"]
        # run every open arm top -> bottom (mostly vertical) or left -> right, so its
        # per-side list reads in image order
        d = pts[-1] - pts[0]
        if not arm["closed"] and (d[1] < 0 if abs(d[1]) >= abs(d[0]) else d[0] < 0):
            pts = pts[::-1]
            arm["start"], arm["end"] = arm["end"], arm["start"]
        pts = _resample(pts, step)
        pts = _recentre(pts, polys, m, width, arm["closed"], zones)
        if not arm["closed"]:
            if arm["start"] is not None and nodes[arm["start"]]["kind"] == "end":
                pts = _extend_open_end(pts[::-1], polys, width)[::-1]
            if arm["end"] is not None and nodes[arm["end"]]["kind"] == "end":
                pts = _extend_open_end(pts, polys, width)
        pts = _resample(pts, step)
        arm["pts"] = pts
        cum = _cumlen(pts)
        length = float(cum[-1])
        # where the arm passes each through-junction: closest centre-line point
        arm["through"] = [(nid, float(cum[np.argmin(np.linalg.norm(pts - nodes[nid]["centre"], axis=1))]))
                          for nid, _ in arm["through"]]
        blocked, ends = [], []

        def zone(centre, r):
            near = np.nonzero(np.linalg.norm(pts - centre, axis=1) < r)[0]
            if len(near):
                blocked.append((cum[near.min()] - step, cum[near.max()] + step))

        for key, at in (("start", 0.0), ("end", length)):
            nid = arm[key]
            if arm["closed"] or nid is None:
                continue
            if nodes[nid]["kind"] == "end":
                pad = 0.5 * width                  # kept free at open arm ends
                ends.append((at - pad, at + pad))
            else:
                zone(nodes[nid]["centre"], _radius(nodes[nid], width))
        for nid, _ in arm["through"]:
            zone(nodes[nid]["centre"], _radius(nodes[nid], width))
        arm.update(cum=cum, length=length, free=_free_intervals(length, blocked + ends),
                   ends_free=_free_intervals(length, ends))

    # arm ids by position: top-most point first, then left-most
    arms.sort(key=lambda a: (a["pts"][:, 1].min(), a["pts"][:, 0].min()))
    out_arms = []
    for k, arm in enumerate(arms, first_arm):
        pts, cum, length = arm["pts"], arm["cum"], arm["length"]
        cum_mm = _cumlen(px_to_mm(pts))
        cuts = sorted(s for _, s in arm["through"])

        # every centre-line point outside the open-end pads is a candidate station
        valid = []
        for i, s in enumerate(cum):
            if not any(a <= s <= b for a, b in arm["ends_free"]):
                continue
            t = _unit(_at(pts, cum, s + half_t) - _at(pts, cum, s - half_t))
            if t is None:
                continue
            max_w = MAX_WIDTH_RATIO * 2.0 * max(m.half_width(pts[i]), _EPS)
            sec = _section(polys, pts[i], t, width, max_w, px_to_mm)
            if sec is not None:
                valid.append((i, float(s), sec))
        # a slanted corner edge that is almost parallel still widens the section at a
        # mouth: drop widths that jump away from their neighbours (a taper is smooth)
        valid = [v for v in valid if abs(v[2]["gap_mm"] - np.median(
            [u[2]["gap_mm"] for u in valid if abs(u[1] - v[1]) <= 2.0 * width]))  # ±2 widths
            <= WIDTH_JUMP * v[2]["gap_mm"]]
        sections = []
        for i, s, sec in _pick(valid, n, width):
            outside = trusted is not None and not trusted(np.array([sec["p1_px"], sec["p2_px"]])).all()
            sections.append({**sec, "s_mm": float(cum_mm[i]), "outside_calibration": bool(outside),
                             "segment": int(np.searchsorted(cuts, s))})
        stat_secs = [sc for sc in sections if not sc["outside_calibration"]]

        # orientation: curved if the tangent turns a lot (only outside junction zones, so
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
                     "gap_mm": _stats([sc["gap_mm"] for sc in stat_secs if sc["segment"] == i])}
                    for i in range(len(bounds) - 1)]

        out_arms.append({
            "id": k,
            "orientation": orientation,
            "closed": bool(arm["closed"]),
            "length_mm": round(float(cum_mm[-1]), S.out_decimals),
            "ends": [bounds[0], bounds[-1]],
            "through": through_ids,
            "polyline_px": pts,
            "sections": sections,
            "segments": segments,
            "gap_mm": _stats([sc["gap_mm"] for sc in stat_secs]),
            "outside_calibration": len(sections) - len(stat_secs),
        })

    junctions = []
    for nid, k in jid.items():
        nd = nodes[nid]
        junctions.append({"id": k, "type": nd["type"], "degree": nd["degree"],
                          "centre_px": nd["centre"], "radius_px": nd["half"],
                          "centre_mm": px_to_mm(np.array([nd["centre"]]))[0],
                          "arms": [a["id"] for a in out_arms
                                   if k in a["ends"] or k in a["through"]]})
    centre = np.vstack(polys).mean(axis=0)
    return {"width_mm": to_mm_len(centre, centre + [width, 0.0]),
            "shape": _network_shape(junctions, out_arms),
            "junctions": junctions, "arms": out_arms}
