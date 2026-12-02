"""
Module 6 - segmentation & shape analysis, plus the lab's Module 3.3/3.4 material
(basic/global/adaptive/Gaussian-adaptive/Otsu thresholding, watershed, region growing, K-Means) and morphology.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi

from ..registry import ParamError, Result, operation, p_bool, p_float, p_int, p_select
from ..services import plotting
from ..utils.imaging import clip_uint8, to_gray, to_rgb
from .quantization import kmeans_quantize

MAX_TWO_PASS_PIXELS = 500_000


# ------------------------------------------------------------------ thresholding
@operation(
    id="threshold", category="segmentation", title="Thresholding (global / adaptive / Otsu)",
    params=[p_select("method", "Method", "otsu", [("manual", "Global: fixed T"), ("otsu", "Global: Otsu (automatic T)"), ("mean", "Global: mean intensity"),
                                                  ("adaptive_mean", "Adaptive: local mean"), ("adaptive_gaussian", "Adaptive: local Gaussian")]),
            p_int("t", "T (fixed method)", 128, 0, 255), p_int("block", "Block size (adaptive, odd)", 11, 3, 101, step=2),
            p_int("c", "Constant C (adaptive)", 2, -50, 50), p_bool("invert", "Invert (objects = white when they are dark)", False)],
    info={"summary": "Separates objects from background by intensity. A global threshold uses one T for the whole image (the lab used 128 and 100); Otsu chooses T automatically; adaptive thresholding compares each pixel with the mean (or Gaussian-weighted mean) of its neighbourhood minus C, which copes with uneven lighting.",
          "formula": "g = 255 if f > T else 0     Otsu: T = argmax σ²_B(T)     Adaptive: T(x,y) = local mean(x,y) − C",
          "inputs": "Method, T, block size, C, invert", "outputs": "Binary segmentation and the histogram with the threshold"})
def threshold(img, p, ctx):
    g = to_gray(img)
    kind = cv2.THRESH_BINARY_INV if p["invert"] else cv2.THRESH_BINARY
    panels, t = [], None
    if p["method"] in ("adaptive_mean", "adaptive_gaussian"):
        block = p["block"] | 1
        a = cv2.ADAPTIVE_THRESH_MEAN_C if p["method"] == "adaptive_mean" else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
        out = cv2.adaptiveThreshold(g, 255, a, kind, block, p["c"])
    else:
        if p["method"] == "otsu":
            t, out = cv2.threshold(g, 0, 255, kind + cv2.THRESH_OTSU)
        else:
            t = float(p["t"] if p["method"] == "manual" else g.mean())
            _, out = cv2.threshold(g, t, 255, kind)
        panels.append({"title": "Histogram with threshold", "image": plotting.histogram_chart(g, "Threshold position", vline=t)})
    white = float((out == 255).mean() * 100)
    m = {"Method": p["method"], "White pixels": f"{white:.2f} %"}
    if t is not None:
        m["Threshold T"] = round(float(t), 3)
    return Result(image=out, panels=panels, metrics=m, label=f"Threshold {p['method']}")


# ------------------------------------------------------------------ connected component labelling
def two_pass_labeling(mask: np.ndarray, connectivity: int = 8):
    """Classic two-pass connected-component labelling with union-find (equivalence table)."""
    h, w = mask.shape
    m = mask.tolist()
    labels = [[0] * w for _ in range(h)]
    parent = [0]

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    nxt = 1
    for y in range(h):
        row, lrow = m[y], labels[y]
        for x in range(w):
            if not row[x]:
                continue
            neigh = []
            if x > 0 and lrow[x - 1]:
                neigh.append(lrow[x - 1])
            if y > 0:
                up = labels[y - 1]
                if up[x]:
                    neigh.append(up[x])
                if connectivity == 8:
                    if x > 0 and up[x - 1]:
                        neigh.append(up[x - 1])
                    if x < w - 1 and up[x + 1]:
                        neigh.append(up[x + 1])
            if not neigh:
                parent.append(nxt)
                lrow[x] = nxt
                nxt += 1
            else:
                mn = min(neigh)
                lrow[x] = mn
                for n in neigh:
                    union(mn, n)
    roots = np.array([find(i) for i in range(nxt)])                                # second pass
    _, remap = np.unique(roots, return_inverse=True)
    remap = remap.astype(np.int32)
    remap[0] = 0
    # unique() sorts roots, so label 0 stays 0 because root of 0 is 0 (the smallest)
    lab = remap[np.array(labels, dtype=np.int32)] if h * w else np.zeros((h, w), np.int32)
    return lab, int(lab.max())


def binary_mask(img, p) -> np.ndarray:
    g = to_gray(img)
    if p["source"] == "existing":
        m = g > 127
    elif p["source"] == "manual":
        m = g > p["t"]
    else:
        t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = g > t
    return ~m if p["objects"] == "dark" else m


def measure_objects(labels: np.ndarray, n: int):
    """Area, perimeter, centroid, bounding box, circularity for every label 1..n."""
    out = []
    slices = ndi.find_objects(labels)
    for i in range(1, n + 1):
        sl = slices[i - 1]
        if sl is None:
            continue
        sub = (labels[sl] == i).astype(np.uint8)
        ys, xs = np.nonzero(sub)
        area = int(sub.sum())
        cnts, _ = cv2.findContours(np.pad(sub, 1), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        perim = float(sum(cv2.arcLength(c, True) for c in cnts))
        x0, y0 = sl[1].start, sl[0].start
        out.append({"id": i, "area": area, "perimeter": perim, "cx": float(xs.mean() + x0), "cy": float(ys.mean() + y0),
                    "x": x0, "y": y0, "w": sl[1].stop - x0, "h": sl[0].stop - y0,
                    "circularity": float(4 * np.pi * area / perim ** 2) if perim > 0 else 0.0})
    return out


@operation(
    id="connected_components", category="segmentation", title="Connected components & object measurements",
    params=[p_select("source", "Binary mask from", "otsu", [("otsu", "Otsu threshold"), ("manual", "Fixed threshold T"), ("existing", "Image is already binary (white = object)")]),
            p_int("t", "T (fixed)", 128, 0, 255), p_select("objects", "Objects are", "bright", [("bright", "Bright"), ("dark", "Dark")]),
            p_select("connectivity", "Connectivity", "8", [("4", "4-connected"), ("8", "8-connected")]),
            p_int("min_area", "Ignore objects smaller than (px)", 20, 0, 100000),
            p_select("engine", "Labelling algorithm", "two_pass", [("two_pass", "Two-pass with union-find (own implementation)"), ("opencv", "OpenCV connectedComponents")])],
    info={"summary": "Labels every group of connected foreground pixels with its own number, then measures each object: area (pixel count), perimeter (length of the outer contour), centroid (mean pixel position) and bounding box. The two-pass algorithm scans the image once assigning provisional labels, records which labels touch (equivalences), then relabels with the smallest equivalent label.",
          "formula": "Area = #pixels   Centroid = (Σx/A, Σy/A)   Perimeter = contour length   Circularity = 4πA/P²   (1.0 = perfect circle)",
          "inputs": "Mask source, objects bright/dark, 4/8-connectivity, minimum area, algorithm", "outputs": "Annotated image (boxes, ids, centroids), label map, object table, object count"})
def connected_components(img, p, ctx):
    mask = binary_mask(img, p)
    conn = int(p["connectivity"])
    note = ""
    if p["engine"] == "two_pass" and mask.size <= MAX_TWO_PASS_PIXELS:
        labels, n = two_pass_labeling(mask, conn)
    else:
        if p["engine"] == "two_pass":
            note = f"Image has more than {MAX_TWO_PASS_PIXELS // 1000}k pixels; OpenCV labelling was used for speed."
        n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=conn)
        n -= 1
    objs = measure_objects(labels, n)
    kept = [o for o in objs if o["area"] >= p["min_area"]]
    rgb = to_rgb(img).copy()
    fs = max(0.4, min(rgb.shape[:2]) / 700)
    for o in kept:
        cv2.rectangle(rgb, (o["x"], o["y"]), (o["x"] + o["w"] - 1, o["y"] + o["h"] - 1), (255, 0, 0), max(1, int(fs * 2)))
        cv2.circle(rgb, (int(round(o["cx"])), int(round(o["cy"]))), max(2, int(fs * 3)), (0, 255, 0), -1)
        cv2.putText(rgb, str(o["id"]), (o["x"], max(10, o["y"] - 3)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 0), max(1, int(fs * 2)), cv2.LINE_AA)
    rng = np.random.default_rng(3)
    colors = np.vstack([[0, 0, 0], rng.integers(60, 255, (max(n, 1), 3))]).astype(np.uint8)
    keep_ids = {o["id"] for o in kept}
    shown = np.where(np.isin(labels, list(keep_ids)), labels, 0) if keep_ids else np.zeros_like(labels)
    areas = [o["area"] for o in kept]
    rows = [[o["id"], o["area"], f"{o['perimeter']:.1f}", f"({o['cx']:.1f}, {o['cy']:.1f})", f"({o['x']}, {o['y']}, {o['w']}×{o['h']})", f"{o['circularity']:.3f}"]
            for o in sorted(kept, key=lambda o: -o["area"])[:200]]
    return Result(image=rgb, message=note,
                  panels=[{"title": "Label map (each object a colour)", "image": colors[shown]}, {"title": "Binary mask", "image": (mask * 255).astype(np.uint8)}],
                  tables=[{"title": "Objects" + (" (largest 200)" if len(kept) > 200 else ""), "columns": ["ID", "Area (px)", "Perimeter", "Centroid (x, y)", "Bounding box (x, y, w×h)", "Circularity"], "rows": rows}],
                  metrics={"Objects counted": len(kept), "Components found (before size filter)": n, "Total area": int(sum(areas)),
                           "Mean area": round(float(np.mean(areas)), 2) if areas else 0, "Algorithm": "two-pass" if (p["engine"] == "two_pass" and mask.size <= MAX_TWO_PASS_PIXELS) else "opencv"},
                  label=f"Components ({len(kept)} objects)")


# ------------------------------------------------------------------ lab extras
@operation(
    id="region_growing", category="segmentation", title="Region growing",
    params=[p_int("seed_x", "Seed x (−1 = image centre)", -1, -1, 100000, pick="x", group="s"), p_int("seed_y", "Seed y (−1 = image centre)", -1, -1, 100000, pick="y", group="s"),
            p_int("tolerance", "Similarity threshold", 15, 0, 255), p_select("output", "Show", "overlay", [("overlay", "Region highlighted on the image"), ("mask", "Binary region mask")])],
    info={"summary": "From a seed pixel, grows through 4-connected neighbours whose intensity differs from the seed's by at most the threshold (the lab's stack-based algorithm). Implemented as connected-component labelling of the pixels that satisfy the similarity test, keeping the component that contains the seed — the same region the lab's loop produces, but fast.",
          "formula": "region = { pixels 4-connected to the seed with |f(x,y) − f(seed)| ≤ T }", "inputs": "Seed, threshold", "outputs": "Region mask/overlay and its area"})
def region_growing(img, p, ctx):
    g = to_gray(img)
    h, w = g.shape
    sx = w // 2 if p["seed_x"] < 0 else p["seed_x"]
    sy = h // 2 if p["seed_y"] < 0 else p["seed_y"]
    if not (0 <= sx < w and 0 <= sy < h):
        raise ParamError(f"Seed ({sx}, {sy}) is outside the image.")
    sim = np.abs(g.astype(np.int16) - int(g[sy, sx])) <= p["tolerance"]
    lab, _ = ndi.label(sim, structure=ndi.generate_binary_structure(2, 1))
    region = lab == lab[sy, sx]
    mask = (region * 255).astype(np.uint8)
    if p["output"] == "mask":
        out = mask
    else:
        out = to_rgb(img).copy()
        out[region] = (0.45 * out[region] + 0.55 * np.array([255, 0, 0])).astype(np.uint8)
        cv2.circle(out, (sx, sy), max(3, min(h, w) // 120), (255, 255, 0), -1)
    return Result(image=out, metrics={"Seed": f"({sx}, {sy})", "Seed value": int(g[sy, sx]), "Region area": int(region.sum()), "Share of image": f"{region.mean() * 100:.2f} %"}, label="Region growing")


@operation(
    id="watershed", category="segmentation", title="Watershed segmentation",
    params=[p_select("objects", "Objects are", "dark", [("dark", "Dark on light background"), ("bright", "Bright on dark background")]),
            p_int("open_iter", "Opening iterations", 2, 0, 10), p_float("fg", "Sure-foreground threshold (× max distance)", 0.5, 0.05, 0.95, step=0.05)],
    info={"summary": "The lab's marker-based watershed: Otsu threshold → morphological opening → sure background (dilate) → distance transform → sure foreground (threshold at a fraction of the maximum distance) → unknown region → markers → cv2.watershed. Boundaries between touching objects are drawn in red.",
          "formula": "markers = connected components of sure foreground (+1), unknown = 0;  flooding from markers; boundary pixels = −1",
          "inputs": "Object polarity, opening iterations, foreground fraction", "outputs": "Image with red boundaries, segment count, intermediate steps"})
def watershed(img, p, ctx):
    g = to_gray(img)
    rgb = to_rgb(img).copy()
    _, binary = cv2.threshold(g, 0, 255, (cv2.THRESH_BINARY_INV if p["objects"] == "dark" else cv2.THRESH_BINARY) + cv2.THRESH_OTSU)
    if binary.min() == binary.max():
        raise ParamError("The image has no distinct objects and background (the threshold gives one flat region).")
    k = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k, iterations=p["open_iter"])
    sure_bg = cv2.dilate(opening, k, iterations=3)
    dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    if dist.max() == 0:
        raise ParamError("No foreground found for watershed. Try the other 'Objects are' setting.")
    _, sure_fg = cv2.threshold(dist, p["fg"] * dist.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)
    n, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(rgb, markers.astype(np.int32))
    out = rgb.copy()
    out[markers == -1] = (255, 0, 0)
    dn = (dist / dist.max() * 255).astype(np.uint8)
    return Result(image=out, panels=[{"title": "Binary (Otsu)", "image": binary}, {"title": "Sure foreground", "image": sure_fg}, {"title": "Distance transform", "image": dn}],
                  metrics={"Segments (objects)": int(n - 1), "Boundary pixels": int((markers == -1).sum())}, label=f"Watershed ({n - 1} segments)")


@operation(
    id="kmeans_segmentation", category="segmentation", title="K-Means segmentation",
    params=[p_int("k", "Clusters K", 3, 2, 16), p_select("output", "Show", "means", [("means", "Pixels replaced by cluster mean"), ("labels", "Distinct colour per cluster")])],
    info={"summary": "Clusters pixels by colour (or intensity) into K groups; each group is one segment. The lab used K = 3 on RGB values.", "formula": "minimise Σ ‖x_i − μ_{c(i)}‖²",
          "inputs": "K, display mode", "outputs": "Segmented image, cluster sizes"})
def kmeans_segmentation(img, p, ctx):
    means, centers, labels = kmeans_quantize(img, p["k"])
    counts = np.bincount(labels, minlength=p["k"])
    out = means
    if p["output"] == "labels":
        pal = np.array([[230, 25, 75], [60, 180, 75], [0, 130, 200], [245, 130, 48], [145, 30, 180], [70, 240, 240], [240, 50, 230], [210, 245, 60],
                        [250, 190, 190], [0, 128, 128], [230, 190, 255], [170, 110, 40], [255, 250, 200], [128, 0, 0], [170, 255, 195], [128, 128, 0]], np.uint8)
        out = pal[labels].reshape(img.shape[:2] + (3,))
    return Result(image=out, tables=[{"title": "Segments", "columns": ["Cluster", "Pixels", "Share"], "rows": [[i, int(c), f"{c / labels.size * 100:.2f} %"] for i, c in enumerate(counts)]}],
                  metrics={"K": p["k"]}, label=f"K-Means segmentation K={p['k']}")


@operation(
    id="morphology", category="segmentation", title="Morphological operations",
    params=[p_select("op", "Operation", "open", [("erode", "Erosion"), ("dilate", "Dilation"), ("open", "Opening (erode → dilate)"), ("close", "Closing (dilate → erode)"),
                                                  ("gradient", "Gradient (dilate − erode)"), ("tophat", "Top-hat"), ("blackhat", "Black-hat")]),
            p_select("shape", "Structuring element", "rect", [("rect", "Rectangle"), ("ellipse", "Ellipse"), ("cross", "Cross")]),
            p_int("size", "Element size (odd)", 3, 1, 31, step=2), p_int("iterations", "Iterations", 1, 1, 10)],
    info={"summary": "Shape-based operations (Lab 1, Session 4 contents). Erosion shrinks bright objects, dilation grows them, opening removes small bright specks, closing fills small dark holes.",
          "formula": "Erosion: (f ⊖ B)(x,y) = min over B;   Dilation: (f ⊕ B) = max over B;   Opening = (f ⊖ B) ⊕ B;   Closing = (f ⊕ B) ⊖ B",
          "inputs": "Operation, element shape and size, iterations", "outputs": "Processed image (per channel for colour)"})
def morphology(img, p, ctx):
    s = p["size"] | 1
    shape = {"rect": cv2.MORPH_RECT, "ellipse": cv2.MORPH_ELLIPSE, "cross": cv2.MORPH_CROSS}[p["shape"]]
    k = cv2.getStructuringElement(shape, (s, s))
    code = {"erode": cv2.MORPH_ERODE, "dilate": cv2.MORPH_DILATE, "open": cv2.MORPH_OPEN, "close": cv2.MORPH_CLOSE,
            "gradient": cv2.MORPH_GRADIENT, "tophat": cv2.MORPH_TOPHAT, "blackhat": cv2.MORPH_BLACKHAT}[p["op"]]
    return Result(image=cv2.morphologyEx(img, code, k, iterations=p["iterations"]), label=f"Morphology {p['op']}")
