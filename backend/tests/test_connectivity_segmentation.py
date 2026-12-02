"""Modules 5 and 6 - hand-computed values, scipy/OpenCV cross-checks."""
import cv2
import numpy as np
import pytest
from scipy import ndimage as ndi
from skimage import data

from backend.algorithms import connectivity as C
from backend.algorithms.segmentation import measure_objects, two_pass_labeling
from backend.registry import ParamError
from .helpers import run

FULL = np.ones((20, 20), bool)


def test_distances():
    assert C.euclidean((0, 0), (3, 4)) == 5.0 and C.city_block((0, 0), (3, 4)) == 7 and C.chessboard((0, 0), (3, 4)) == 4
    r = run("distance_metrics", data.camera(), x1=0, y1=0, x2=3, y2=4)
    assert [row[2] for row in r.tables[0]["rows"]] == ["5.0000", 7, 4]
    with pytest.raises(ParamError):
        run("distance_metrics", data.camera(), x1=0, y1=0, x2=9999, y2=4)


def test_neighbourhoods():
    assert sorted(C.n4((5, 5))) == [(4, 5), (5, 4), (5, 6), (6, 5)]
    assert sorted(C.nd((5, 5))) == [(4, 4), (4, 6), (6, 4), (6, 6)] and len(C.n8((5, 5))) == 8
    assert len(C.n8((0, 0), (10, 10))) == 3 and len(C.n4((0, 5), (10, 10))) == 3
    r = run("neighborhood_demo", data.camera(), x=0, y=0)
    assert [row[1] for row in r.tables[0]["rows"]] == [2, 1, 3] and r.metrics["On the border"] == "yes"


def test_adjacency_types():
    m = np.zeros((5, 5), bool)
    m[1, 1] = m[2, 2] = True                                   # diagonal pair, nothing in between
    assert not C.is_adjacent((1, 1), (2, 2), m, "4") and C.is_adjacent((1, 1), (2, 2), m, "8") and C.is_adjacent((1, 1), (2, 2), m, "m")
    m[1, 2] = True                                             # pixel (2,1) is a common 4-neighbour inside V
    assert C.is_adjacent((1, 1), (2, 2), m, "8") and not C.is_adjacent((1, 1), (2, 2), m, "m")
    assert C.is_adjacent((1, 1), (2, 1), m, "m") and C.is_adjacent((2, 1), (2, 2), m, "m")
    assert not C.is_adjacent((1, 1), (3, 3), m, "8") and not C.is_adjacent((0, 0), (1, 1), m, "8")   # (0,0) not in V


def test_adjacency_operation_text():
    g = np.zeros((10, 10), np.uint8); g[1, 1] = g[2, 2] = 200
    r = run("adjacency_check", g, x1=1, y1=1, x2=2, y2=2, v_source="range", v_min=100, v_max=255)
    assert [row[1] for row in r.tables[0]["rows"]] == ["no", "YES", "YES"]


def test_shortest_paths_equal_distances_on_full_mask():
    p, q = (2, 3), (14, 9)
    assert len(C.shortest_path(FULL, p, q, "4")) - 1 == C.city_block(p, q)
    assert len(C.shortest_path(FULL, p, q, "8")) - 1 == C.chessboard(p, q)
    assert len(C.shortest_path(FULL, p, q, "m")) - 1 >= C.chessboard(p, q)


def test_shortest_path_with_wall():
    m = np.ones((9, 9), bool); m[:, 4] = False; m[8, 4] = True       # wall with a gap at the bottom
    path = C.shortest_path(m, (0, 0), (8, 0), "4")
    assert path is not None and (4, 8) in path and len(path) - 1 == 8 + 8 + 8
    m[8, 4] = False
    assert C.shortest_path(m, (0, 0), (8, 0), "8") is None
    diag = np.zeros((4, 4), bool); np.fill_diagonal(diag, True)
    assert C.shortest_path(diag, (0, 0), (3, 3), "4") is None and len(C.shortest_path(diag, (0, 0), (3, 3), "8")) == 4


def test_path_operation():
    img = np.full((30, 40), 120, np.uint8)
    r = run("shortest_path", img, x1=2, y1=2, x2=12, y2=9, kind="8", v_min=100, v_max=140)
    assert r.image.shape == (30, 40, 3) and r.tables[0]["rows"][0][1] == 17 and r.tables[0]["rows"][1][1] == 10
    assert tuple(r.image[2, 2]) == (0, 255, 0) and tuple(r.image[9, 12]) == (0, 120, 255)      # start green, end blue
    assert (r.image == (255, 0, 0)).all(axis=2).sum() == 6                                       # 11 path pixels minus those covered by the two radius-2 markers
    far = run("shortest_path", img, x1=2, y1=2, x2=12, y2=9, v_min=0, v_max=50)
    assert far.message and far.image is not None
    with pytest.raises(ParamError):
        run("shortest_path", np.zeros((700, 700), np.uint8))


def test_graph_counts():
    g = np.zeros((8, 8), np.uint8); g[1:3, 1:3] = 255; g[5:7, 5:7] = 255
    r = run("connectivity_graph", g, x0=0, y0=0, size=8, kind="4", v_min=255, v_max=255)
    assert r.metrics["Nodes (pixels in V)"] == 8 and r.metrics["Edges"] == 8 and r.metrics["Connected components"] == 2
    assert run("connectivity_graph", g, x0=0, y0=0, size=8, kind="8", v_min=255, v_max=255).metrics["Edges"] == 12
    assert run("connectivity_graph", g, x0=0, y0=0, size=8, kind="m", v_min=255, v_max=255).metrics["Edges"] == 8


def test_distance_transform_matches_scipy():
    m = np.zeros((40, 40), np.uint8); m[5:30, 8:35] = 255
    r = run("distance_transform", m, metric="euclidean", source="existing")
    ref = ndi.distance_transform_edt(m > 0)
    assert abs(r.metrics["Max distance"] - ref.max()) < 0.5
    assert abs(run("distance_transform", m, metric="cityblock", source="existing").metrics["Max distance"] - ndi.distance_transform_cdt(m > 0, metric="taxicab").max()) <= 1
    assert abs(run("distance_transform", m, metric="chessboard", source="existing").metrics["Max distance"] - ndi.distance_transform_cdt(m > 0, metric="chessboard").max()) <= 1


@pytest.mark.parametrize("conn", [4, 8])
def test_two_pass_equals_scipy(conn):
    rng = np.random.default_rng(conn)
    mask = ndi.binary_dilation(rng.random((60, 70)) > 0.88, iterations=1) & (rng.random((60, 70)) > 0.2)
    lab, n = two_pass_labeling(mask, conn)
    ref, rn = ndi.label(mask, structure=ndi.generate_binary_structure(2, 1 if conn == 4 else 2))
    assert n == rn
    pairs = set(zip(lab.ravel().tolist(), ref.ravel().tolist()))
    assert len(pairs) == n + 1                                   # same partition (one-to-one label mapping)


def test_two_pass_handles_u_shape_merging():
    m = np.array([[1, 0, 1], [1, 0, 1], [1, 1, 1]], bool)       # two arms merge at the bottom -> one component
    assert two_pass_labeling(m, 4)[1] == 1
    assert two_pass_labeling(np.zeros((5, 5), bool), 8)[1] == 0


def test_object_measurements_exact():
    mask = np.zeros((50, 60), np.uint8)
    mask[10:20, 5:25] = 255                                     # 10 x 20 rectangle, area 200
    cv2.circle(mask, (45, 30), 8, 255, -1)
    img = mask.copy()
    r = run("connected_components", img, source="existing", min_area=5)
    assert r.metrics["Objects counted"] == 2
    rect = next(row for row in r.tables[0]["rows"] if row[1] == 200)
    assert rect[3] == "(14.5, 14.5)" and rect[4] == "(5, 10, 20×10)" and float(rect[2]) == 56.0      # contour through pixel centres: 2(19+9)
    circ = next(row for row in r.tables[0]["rows"] if row[1] != 200)
    assert abs(int(circ[1]) - np.pi * 64) < 12 and float(circ[5]) > 0.8
    assert r.image.shape == (50, 60, 3)
    assert run("connected_components", img, source="existing", min_area=500).metrics["Objects counted"] == 0


def test_coins_count_with_real_image():
    coins = data.coins()
    r = run("connected_components", coins, source="otsu", objects="bright", min_area=300)
    cv = run("connected_components", coins, source="otsu", objects="bright", min_area=300, engine="opencv")
    assert r.metrics["Objects counted"] == cv.metrics["Objects counted"] >= 15
    big = run("connected_components", np.zeros((800, 800), np.uint8) + 5, source="otsu")
    assert big.message and big.metrics["Algorithm"] == "opencv"


def test_threshold_methods():
    g = data.camera()
    for m in ("manual", "otsu", "mean", "adaptive_mean", "adaptive_gaussian"):
        out = run("threshold", g, method=m).image
        assert set(np.unique(out)) <= {0, 255}
    r = run("threshold", g, method="manual", t=100)
    assert np.array_equal(r.image, np.where(g > 100, 255, 0).astype(np.uint8))
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    assert run("threshold", g, method="otsu").metrics["Threshold T"] == t
    assert np.array_equal(run("threshold", g, method="manual", t=100, invert=True).image, 255 - r.image)
    assert len(run("threshold", data.astronaut(), method="otsu").image.shape) == 2


def test_region_growing_matches_lab_algorithm():
    g = data.camera()[:80, :80]
    # lab algorithm: stack-based 4-connected flood with |f - seed| <= T
    sx, sy, T = 40, 40, 20
    seed = int(g[sy, sx]); visited = np.zeros(g.shape, bool); region = np.zeros(g.shape, bool); stack = [(sx, sy)]
    while stack:
        x, y = stack.pop()
        if x < 0 or x >= 80 or y < 0 or y >= 80 or visited[y, x]:
            continue
        visited[y, x] = True
        if abs(int(g[y, x]) - seed) <= T:
            region[y, x] = True
            stack += [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
    r = run("region_growing", g, seed_x=sx, seed_y=sy, tolerance=T, output="mask")
    assert np.array_equal(r.image > 0, region)
    assert run("region_growing", g, output="overlay").image.shape == (80, 80, 3)
    with pytest.raises(ParamError):
        run("region_growing", g, seed_x=500, seed_y=1)


def test_watershed_kmeans_morphology():
    coins = data.coins()
    w = run("watershed", coins, objects="dark")
    assert w.image.shape == coins.shape + (3,) and w.metrics["Boundary pixels"] > 0 and w.metrics["Segments (objects)"] >= 2
    with pytest.raises(ParamError):
        run("watershed", np.zeros((40, 40), np.uint8))
    km = run("kmeans_segmentation", data.astronaut(), k=3, output="labels").image
    assert len(np.unique(km.reshape(-1, 3), axis=0)) == 3
    m = np.zeros((20, 20), np.uint8); m[5:15, 5:15] = 255
    assert run("morphology", m, op="erode", size=3).image.sum() == 255 * 64
    assert run("morphology", m, op="dilate", size=3).image.sum() == 255 * 144
    assert run("morphology", data.astronaut(), op="gradient").image.shape == (512, 512, 3)
