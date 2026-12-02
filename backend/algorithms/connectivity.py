"""
Module 5 - spatial distance, neighbourhoods, adjacency and paths between pixels.

Coordinates are (x, y) = (column, row), origin at the top-left. The set V of "similar" intensities is either
the whole range [v_min, v_max] or the white pixels of an Otsu mask (so the binary-image definition V = {255} is available).
"""
from collections import deque

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..registry import ParamError, Result, operation, p_float, p_int, p_select
from ..services import plotting
from ..utils.imaging import to_gray, to_rgb

MAX_PATH_PIXELS = 300_000
N4_OFFSETS = [(1, 0), (-1, 0), (0, 1), (0, -1)]
ND_OFFSETS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]


# ------------------------------------------------------------------ pure functions (unit-tested)
def euclidean(p, q):
    return float(np.hypot(p[0] - q[0], p[1] - q[1]))


def city_block(p, q):
    return abs(p[0] - q[0]) + abs(p[1] - q[1])


def chessboard(p, q):
    return max(abs(p[0] - q[0]), abs(p[1] - q[1]))


def n4(p, shape=None):
    pts = [(p[0] + dx, p[1] + dy) for dx, dy in N4_OFFSETS]
    return [q for q in pts if _inside(q, shape)]


def nd(p, shape=None):
    pts = [(p[0] + dx, p[1] + dy) for dx, dy in ND_OFFSETS]
    return [q for q in pts if _inside(q, shape)]


def n8(p, shape=None):
    return n4(p, shape) + nd(p, shape)


def _inside(q, shape):
    return shape is None or (0 <= q[0] < shape[1] and 0 <= q[1] < shape[0])


def is_adjacent(p, q, mask: np.ndarray, kind: str) -> bool:
    """4-, 8- or m-adjacency of pixels p, q (both must belong to V = True entries of mask)."""
    shape = mask.shape
    if not (_inside(p, shape) and _inside(q, shape)) or not (mask[p[1], p[0]] and mask[q[1], q[0]]) or p == q:
        return False
    if kind == "4":
        return q in n4(p, shape)
    if kind == "8":
        return q in n8(p, shape)
    if q in n4(p, shape):
        return True
    if q in nd(p, shape):
        common = set(n4(p, shape)) & set(n4(q, shape))
        return not any(mask[c[1], c[0]] for c in common)           # m-adjacency rule
    return False


def neighbors_in_graph(p, mask, kind):
    cand = n4(p, mask.shape) if kind == "4" else n8(p, mask.shape)
    return [q for q in cand if is_adjacent(p, q, mask, kind)]


def shortest_path(mask: np.ndarray, start, goal, kind: str):
    """Breadth-first search; returns the list of pixels from start to goal, or None."""
    if not (_inside(start, mask.shape) and _inside(goal, mask.shape)) or not mask[start[1], start[0]] or not mask[goal[1], goal[0]]:
        return None
    prev = {start: None}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        if cur == goal:
            path = []
            while cur is not None:
                path.append(cur)
                cur = prev[cur]
            return path[::-1]
        for q in neighbors_in_graph(cur, mask, kind):
            if q not in prev:
                prev[q] = cur
                queue.append(q)
    return None


def components_of_graph(mask, kind):
    """Number of connected components of the pixel graph (BFS)."""
    seen = np.zeros(mask.shape, bool)
    count = 0
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        count += 1
        seen[y, x] = True
        queue = deque([(int(x), int(y))])
        while queue:
            cur = queue.popleft()
            for q in neighbors_in_graph(cur, mask, kind):
                if not seen[q[1], q[0]]:
                    seen[q[1], q[0]] = True
                    queue.append(q)
    return count


# ------------------------------------------------------------------ parameter helpers
V_PARAMS = [p_select("v_source", "Set V of similar pixels", "range", [("range", "Intensity range [min, max]"), ("otsu", "White pixels of an Otsu mask (V = {255})")]),
            p_int("v_min", "V minimum", 0, 0, 255), p_int("v_max", "V maximum", 255, 0, 255)]


def value_mask(img, p) -> np.ndarray:
    g = to_gray(img)
    if p["v_source"] == "otsu":
        t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return g > t
    if p["v_min"] > p["v_max"]:
        raise ParamError("V minimum must not exceed V maximum.")
    return (g >= p["v_min"]) & (g <= p["v_max"])


def check_point(img, x, y, name="Point"):
    h, w = img.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        raise ParamError(f"{name} ({x}, {y}) is outside the {w}×{h} image.")
    return (int(x), int(y))


def draw_patch(patch_vals, marks, scale=44, title=""):
    """Enlarged grid of pixel values; marks = {(col,row): bgr colour}."""
    ph, pw = patch_vals.shape
    canvas = np.full((ph * scale, pw * scale, 3), 255, np.uint8)
    for r in range(ph):
        for c in range(pw):
            v = int(patch_vals[r, c])
            col = marks.get((c, r), (int(v),) * 3)
            cv2.rectangle(canvas, (c * scale, r * scale), ((c + 1) * scale - 1, (r + 1) * scale - 1), col, -1)
            cv2.rectangle(canvas, (c * scale, r * scale), ((c + 1) * scale - 1, (r + 1) * scale - 1), (90, 90, 90), 1)
            txt_col = (0, 0, 0) if (sum(col) / 3 > 140) else (255, 255, 255)
            cv2.putText(canvas, str(v), (c * scale + 4, r * scale + scale // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, txt_col, 1, cv2.LINE_AA)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------------ operations
@operation(
    id="distance_metrics", category="connectivity", title="Distance between two pixels", mode="analysis",
    params=[p_int("x1", "Pixel p: x", 5, 0, 100000, pick="x", group="p"), p_int("y1", "Pixel p: y", 5, 0, 100000, pick="y", group="p"),
            p_int("x2", "Pixel q: x", 20, 0, 100000, pick="x", group="q"), p_int("y2", "Pixel q: y", 15, 0, 100000, pick="y", group="q"),
            p_int("radius", "Radius for distance 'balls'", 6, 1, 30)],
    info={"summary": "Computes the three standard digital distances between pixel p and pixel q and shows the shapes of all pixels within a given distance of p: a disc for Euclidean, a diamond for city-block, a square for chessboard.",
          "formula": "D_e = √((x−s)² + (y−t)²)     D₄ = |x−s| + |y−t|  (city-block)     D₈ = max(|x−s|, |y−t|)  (chessboard)",
          "inputs": "Coordinates of p and q (click the image, then use 'Use picked pixel'), radius", "outputs": "Three distances, path drawing, distance balls"})
def distance_metrics(img, p, ctx):
    P, Q = check_point(img, p["x1"], p["y1"], "Pixel p"), check_point(img, p["x2"], p["y2"], "Pixel q")
    de, d4, d8 = euclidean(P, Q), city_block(P, Q), chessboard(P, Q)
    rgb = to_rgb(img)
    fig, ax = plt.subplots(figsize=(5, 5 * rgb.shape[0] / rgb.shape[1]))
    ax.imshow(rgb, vmin=0, vmax=255)
    ax.plot([P[0], Q[0]], [P[1], Q[1]], "-", color="#dc2626", label=f"Euclidean {de:.2f}")
    ax.plot([P[0], Q[0], Q[0]], [P[1], P[1], Q[1]], "--", color="#2563eb", label=f"City-block {d4}")
    ax.plot([P[0], P[0] + np.sign(Q[0] - P[0]) * min(abs(Q[0] - P[0]), abs(Q[1] - P[1])), Q[0]],
            [P[1], P[1] + np.sign(Q[1] - P[1]) * min(abs(Q[0] - P[0]), abs(Q[1] - P[1])), Q[1]], ":", color="#16a34a", linewidth=2, label=f"Chessboard {d8}")
    ax.plot(*P, "o", color="yellow", mec="k"); ax.plot(*Q, "s", color="yellow", mec="k")
    ax.annotate("p", P, color="yellow", xytext=(5, -5), textcoords="offset points"); ax.annotate("q", Q, color="yellow", xytext=(5, -5), textcoords="offset points")
    ax.legend(loc="upper right", fontsize=7); ax.axis("off")
    r = p["radius"]
    yy, xx = np.mgrid[-r - 2:r + 3, -r - 2:r + 3]
    balls = []
    for name, d in (("Euclidean ≤ r (disc)", np.hypot(xx, yy)), ("City-block ≤ r (diamond)", np.abs(xx) + np.abs(yy)), ("Chessboard ≤ r (square)", np.maximum(abs(xx), abs(yy)))):
        im = np.where(d <= r, 255, 40).astype(np.uint8)
        im[r + 2, r + 2] = 128
        balls.append({"title": name, "image": cv2.resize(im, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)})
    return Result(panels=[{"title": "Pixels p, q and the three shortest paths", "image": plotting.fig_to_uri(fig)}] + balls,
                  tables=[{"title": "Distances", "columns": ["Metric", "Formula", "Value"], "rows": [
                      ["Euclidean D_e", "√(Δx² + Δy²)", f"{de:.4f}"], ["City-block D₄", "|Δx| + |Δy|", d4], ["Chessboard D₈", "max(|Δx|, |Δy|)", d8]]}],
                  metrics={"p": str(P), "q": str(Q), "Δx, Δy": f"{Q[0] - P[0]}, {Q[1] - P[1]}"})


@operation(
    id="distance_transform", category="connectivity", title="Distance transform map",
    params=[p_select("metric", "Metric", "euclidean", [("euclidean", "Euclidean"), ("cityblock", "City-block (D4)"), ("chessboard", "Chessboard (D8)")]),
            p_select("source", "Foreground mask", "otsu", [("otsu", "Otsu threshold"), ("existing", "Image is already binary (white = object)")]),
            p_select("objects", "Objects are", "bright", [("bright", "Bright"), ("dark", "Dark")]),
            p_select("display", "Display", "gray", [("gray", "Grayscale"), ("color", "Colour map")])],
    info={"summary": "For every foreground pixel, the distance to the nearest background pixel under the chosen metric. Ridge values mark object centres; it is the input of the watershed lab.",
          "formula": "DT(x,y) = min over background pixels (s,t) of  D((x,y),(s,t))", "inputs": "Metric, foreground mask choice", "outputs": "Distance map normalised to 0–255, maximum distance"})
def distance_transform(img, p, ctx):
    g = to_gray(img)
    if p["source"] == "otsu":
        _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + (cv2.THRESH_BINARY_INV if p["objects"] == "dark" else 0) + cv2.THRESH_OTSU)
    else:
        m = np.where(g > 127, 255, 0).astype(np.uint8)
        if p["objects"] == "dark":
            m = 255 - m
    flag = {"euclidean": cv2.DIST_L2, "cityblock": cv2.DIST_L1, "chessboard": cv2.DIST_C}[p["metric"]]
    dt = cv2.distanceTransform(m, flag, cv2.DIST_MASK_PRECISE if flag == cv2.DIST_L2 else 3)
    mx = float(dt.max())
    out = np.clip(dt / mx * 255, 0, 255).astype(np.uint8) if mx > 0 else np.zeros_like(g)
    if p["display"] == "color":
        out = cv2.cvtColor(cv2.applyColorMap(out, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return Result(image=out, panels=[{"title": "Foreground mask", "image": m}], metrics={"Max distance": round(mx, 3), "Foreground pixels": int((m > 0).sum())},
                  label=f"Distance transform ({p['metric']})")


@operation(
    id="neighborhood_demo", category="connectivity", title="Neighbourhoods N4, ND, N8", mode="analysis",
    params=[p_int("x", "Pixel p: x", 10, 0, 100000, pick="x", group="p"), p_int("y", "Pixel p: y", 10, 0, 100000, pick="y", group="p")],
    info={"summary": "Lists and draws the neighbours of a pixel. N₄(p) are the 4 horizontal/vertical neighbours, N_D(p) the 4 diagonal ones and N₈(p) all 8. Pixels on the image border have fewer neighbours.",
          "formula": "N₄(p) = {(x±1,y), (x,y±1)}     N_D(p) = {(x±1,y±1)}     N₈(p) = N₄(p) ∪ N_D(p)", "inputs": "Pixel p", "outputs": "Neighbour coordinates and values, three diagrams"})
def neighborhood_demo(img, p, ctx):
    g = to_gray(img)
    P = check_point(img, p["x"], p["y"])
    r = 2
    y0, x0 = P[1] - r, P[0] - r
    pad = np.pad(g, r, mode="constant")
    patch = pad[P[1]:P[1] + 2 * r + 1, P[0]:P[0] + 2 * r + 1]
    center = (r, r)
    panels, rows = [], []
    for name, fn, col in (("N₄(p)", n4, (0, 120, 255)), ("N_D(p)", nd, (0, 180, 60)), ("N₈(p)", n8, (255, 90, 0))):
        nb = fn(P, g.shape)
        marks = {center: (0, 0, 255)}
        for q in nb:
            marks[(q[0] - P[0] + r, q[1] - P[1] + r)] = col
        panels.append({"title": f"{name}: {len(nb)} neighbours (red = p)", "image": draw_patch(patch, marks)})
        rows.append([name, len(nb), "  ".join(f"({q[0]},{q[1]})={int(g[q[1], q[0]])}" for q in nb)])
    return Result(panels=panels, tables=[{"title": f"Neighbours of p = {P} (value {int(g[P[1], P[0]])})", "columns": ["Set", "Count", "Coordinates = value"], "rows": rows}],
                  metrics={"Pixel p": str(P), "On the border": "yes" if len(n8(P, g.shape)) < 8 else "no"})


@operation(
    id="adjacency_check", category="connectivity", title="4-, 8- and m-adjacency", mode="analysis",
    params=[p_int("x1", "Pixel p: x", 10, 0, 100000, pick="x", group="p"), p_int("y1", "Pixel p: y", 10, 0, 100000, pick="y", group="p"),
            p_int("x2", "Pixel q: x", 11, 0, 100000, pick="x", group="q"), p_int("y2", "Pixel q: y", 11, 0, 100000, pick="y", group="q")] + V_PARAMS,
    info={"summary": "Tests whether pixel q is adjacent to p. Both pixels must have values in V. 4-adjacency: q ∈ N₄(p). 8-adjacency: q ∈ N₈(p). m-adjacency (mixed): q ∈ N₄(p), or q ∈ N_D(p) and N₄(p) ∩ N₄(q) contains no pixel whose value is in V — this removes the ambiguity of multiple 8-paths.",
          "formula": "m-adjacent ⇔ q∈N₄(p)  OR  ( q∈N_D(p) AND N₄(p)∩N₄(q) ∩ V = ∅ )", "inputs": "p, q, set V", "outputs": "Yes/No for each adjacency type with the reason, diagram"})
def adjacency_check(img, p, ctx):
    mask = value_mask(img, p)
    g = to_gray(img)
    P, Q = check_point(img, p["x1"], p["y1"], "Pixel p"), check_point(img, p["x2"], p["y2"], "Pixel q")
    inV = lambda a: bool(mask[a[1], a[0]])
    rows = []
    for kind, name in (("4", "4-adjacent"), ("8", "8-adjacent"), ("m", "m-adjacent")):
        res = is_adjacent(P, Q, mask, kind)
        if P == Q:
            why = "p and q are the same pixel"
        elif not (inV(P) and inV(Q)):
            why = f"value of {'p' if not inV(P) else 'q'} is not in V"
        elif kind == "4":
            why = "q is in N₄(p)" if res else "q is not in N₄(p)"
        elif kind == "8":
            why = "q is in N₈(p)" if res else "q is not in N₈(p)"
        elif Q in n4(P, mask.shape):
            why = "q is in N₄(p)"
        elif Q in nd(P, mask.shape):
            common = [c for c in set(n4(P, mask.shape)) & set(n4(Q, mask.shape)) if inV(c)]
            why = "diagonal, and N₄(p)∩N₄(q) has no pixel in V" if res else f"diagonal, but common 4-neighbour(s) {sorted(common)} are in V"
        else:
            why = "q is not a neighbour of p"
        rows.append([name, "YES" if res else "no", why])
    r = 2
    cx, cy = (P[0] + Q[0]) // 2, (P[1] + Q[1]) // 2
    h, w = g.shape
    x0, y0 = int(np.clip(cx - 3, 0, max(0, w - 7))), int(np.clip(cy - 3, 0, max(0, h - 7)))
    patch = g[y0:y0 + 7, x0:x0 + 7]
    marks = {}
    for yy in range(patch.shape[0]):
        for xx in range(patch.shape[1]):
            if not mask[y0 + yy, x0 + xx]:
                marks[(xx, yy)] = (200, 200, 255)
    for pt, col in ((P, (0, 0, 255)), (Q, (255, 90, 0))):
        if x0 <= pt[0] < x0 + 7 and y0 <= pt[1] < y0 + 7:
            marks[(pt[0] - x0, pt[1] - y0)] = col
    return Result(panels=[{"title": "Neighbourhood (red = p, blue = q, pink = not in V)", "image": draw_patch(patch, marks)}],
                  tables=[{"title": f"p = {P} (value {int(g[P[1], P[0]])}), q = {Q} (value {int(g[Q[1], Q[0]])})", "columns": ["Type", "Adjacent?", "Reason"], "rows": rows}],
                  metrics={"V": "Otsu white pixels" if p["v_source"] == "otsu" else f"[{p['v_min']}, {p['v_max']}]"})


@operation(
    id="shortest_path", category="connectivity", title="Shortest path between pixels",
    params=[p_int("x1", "Start: x", 5, 0, 100000, pick="x", group="p"), p_int("y1", "Start: y", 5, 0, 100000, pick="y", group="p"),
            p_int("x2", "End: x", 25, 0, 100000, pick="x", group="q"), p_int("y2", "End: y", 20, 0, 100000, pick="y", group="q"),
            p_select("kind", "Path type shown", "8", [("4", "4-path"), ("8", "8-path"), ("m", "m-path")])] + V_PARAMS,
    info={"summary": "Breadth-first search for the shortest path from start to end through pixels whose values are in V, moving only between adjacent pixels (4-, 8- or m-adjacency). The length is the number of steps. When V covers the whole image the 4-path length equals the city-block distance and the 8-path length equals the chessboard distance.",
          "formula": "length = number of moves;  all pixels on the path ∈ V and consecutive pixels are adjacent",
          "inputs": "Start, end, adjacency type, set V", "outputs": "Path drawn on the image, lengths for all three adjacency types, coordinates"})
def shortest_path_op(img, p, ctx):
    h, w = img.shape[:2]
    if h * w > MAX_PATH_PIXELS:
        raise ParamError(f"Path search is limited to {MAX_PATH_PIXELS // 1000}k pixels (this image has {h * w // 1000}k). Resize or crop it first.")
    mask = value_mask(img, p)
    S, E = check_point(img, p["x1"], p["y1"], "Start"), check_point(img, p["x2"], p["y2"], "End")
    paths = {k: shortest_path(mask, S, E, k) for k in ("4", "8", "m")}
    rows = [[f"{k}-path" if k != "m" else "m-path", ("no path" if v is None else len(v) - 1), f"D₄={city_block(S, E)}" if k == "4" else (f"D₈={chessboard(S, E)}" if k == "8" else "")] for k, v in paths.items()]
    chosen = paths[p["kind"]]
    out = to_rgb(img).copy()
    if chosen is None:
        msg = "No path exists between the two pixels inside V — try a wider V range or different points."
    else:
        msg = ""
        for q in chosen:
            out[q[1], q[0]] = (255, 0, 0)
        for q, c in ((S, (0, 255, 0)), (E, (0, 120, 255))):
            cv2.circle(out, q, max(2, min(h, w) // 100), c, -1)
    path_rows = [[i, q[0], q[1]] for i, q in enumerate(chosen[:150])] if chosen else []
    return Result(image=out, message=msg, tables=[{"title": "Shortest path length by adjacency type", "columns": ["Type", "Steps", "Lower bound"], "rows": rows}]
                  + ([{"title": "Path pixels" + (" (first 150)" if chosen and len(chosen) > 150 else ""), "columns": ["#", "x", "y"], "rows": path_rows}] if chosen else []),
                  metrics={"Shown": f"{p['kind']}-path", "Steps": "none" if chosen is None else len(chosen) - 1}, label=f"Shortest {p['kind']}-path")


@operation(
    id="connectivity_graph", category="connectivity", title="Pixel connectivity graph", mode="analysis",
    params=[p_int("x0", "Region left x", 0, 0, 100000, pick="x", group="r"), p_int("y0", "Region top y", 0, 0, 100000, pick="y", group="r"),
            p_int("size", "Region size (px)", 10, 3, 16), p_select("kind", "Adjacency", "8", [("4", "4-adjacency"), ("8", "8-adjacency"), ("m", "m-adjacency")])] + V_PARAMS,
    info={"summary": "Draws the pixel graph of a small region (up to 16×16): every pixel in V is a node and an edge joins two adjacent pixels. Counting connected components of this graph is exactly connected-component labelling. The three adjacency types give different edge sets (m-adjacency removes redundant diagonal edges).",
          "formula": "G = (V_pixels, E) with edge (p,q) ⇔ p and q are adjacent", "inputs": "Region, adjacency type, set V", "outputs": "Graph drawing, node/edge/component counts"})
def connectivity_graph(img, p, ctx):
    full = value_mask(img, p)
    g = to_gray(img)
    h, w = g.shape
    if p["x0"] >= w or p["y0"] >= h:
        raise ParamError("Region start is outside the image.")
    x1, y1 = min(w, p["x0"] + p["size"]), min(h, p["y0"] + p["size"])
    mask = full[p["y0"]:y1, p["x0"]:x1]
    sub = g[p["y0"]:y1, p["x0"]:x1]
    edges = set()
    for y, x in zip(*np.nonzero(mask)):
        for q in neighbors_in_graph((int(x), int(y)), mask, p["kind"]):
            edges.add(tuple(sorted([(int(x), int(y)), q])))
    fig, ax = plt.subplots(figsize=(5.2, 5.2 * mask.shape[0] / mask.shape[1]))
    ax.imshow(sub, cmap="gray", vmin=0, vmax=255, alpha=0.55)
    for a, b in edges:
        ax.plot([a[0], b[0]], [a[1], b[1]], "-", color="#2563eb", linewidth=1.4)
    ys, xs = np.nonzero(mask)
    ax.plot(xs, ys, "o", color="#dc2626", markersize=6)
    ax.plot(*np.nonzero(~mask)[::-1], "x", color="#94a3b8", markersize=5)
    ax.set_title(f"{p['kind']}-adjacency graph", fontsize=10)
    ax.axis("off")
    comps = components_of_graph(mask, p["kind"])
    return Result(panels=[{"title": f"{p['kind']}-adjacency graph (red nodes ∈ V, grey × ∉ V)", "image": plotting.fig_to_uri(fig)}],
                  metrics={"Nodes (pixels in V)": int(mask.sum()), "Edges": len(edges), "Connected components": comps, "Region": f"x {p['x0']}–{x1 - 1}, y {p['y0']}–{y1 - 1}"})
