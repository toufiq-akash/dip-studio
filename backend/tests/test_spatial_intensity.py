"""Modules 9, 10, 11, 15 - checked against cv2 / scipy and hand-calculated values."""
import cv2
import numpy as np
import pytest
from scipy import ndimage as ndi
from skimage import data

from backend.algorithms.spatial_filters import filter2d, gaussian_kernel_1d, parse_kernel
from backend.registry import ParamError
from .helpers import run

CAM = data.camera()
SMALL = CAM[:64, :80]
CTR = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], float)


@pytest.mark.parametrize("pad,cvb", [("zero", cv2.BORDER_CONSTANT), ("replicate", cv2.BORDER_REPLICATE), ("mirror", cv2.BORDER_REFLECT_101)])
def test_correlation_matches_opencv_for_all_paddings(pad, cvb):
    k = np.random.default_rng(0).normal(size=(5, 3))
    mine = filter2d(SMALL, k, "correlation", pad)
    ref = cv2.filter2D(SMALL.astype(np.float64), -1, k, borderType=cvb)
    assert np.abs(mine - ref).max() < 1e-9


@pytest.mark.parametrize("pad", ["zero", "replicate", "mirror"])
def test_convolution_matches_scipy(pad):
    k = np.random.default_rng(1).normal(size=(3, 5))
    ref = ndi.convolve(SMALL.astype(float), k, mode={"zero": "constant", "replicate": "nearest", "mirror": "mirror"}[pad])
    assert np.abs(filter2d(SMALL, k, "convolution", pad) - ref).max() < 1e-9


def test_convolution_is_correlation_with_rotated_kernel_and_asymmetry():
    k = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0.0]])
    f = np.arange(25, dtype=float).reshape(5, 5)
    corr, conv = filter2d(f, k, "correlation"), filter2d(f, k, "convolution")
    assert corr[2, 2] == f[2, 3] and conv[2, 2] == f[2, 1]                    # opposite directions
    assert np.array_equal(conv, filter2d(f, k[::-1, ::-1], "correlation"))
    sym = np.ones((3, 3))
    assert np.array_equal(filter2d(f, sym, "correlation"), filter2d(f, sym, "convolution"))
    assert np.array_equal(filter2d(f, [[0, 0, 0], [0, 1, 0], [0, 0, 0]]), f)  # identity


def test_zero_padding_corner_value():
    f = np.ones((4, 4))
    assert filter2d(f, np.ones((3, 3)), "correlation", "zero")[0, 0] == 4 and filter2d(f, np.ones((3, 3)), "correlation", "replicate")[0, 0] == 9


def test_kernel_filter_operation_and_parse():
    r = run("kernel_filter", SMALL, preset="custom", custom="1 1 1; 1 1 1; 1 1 1", normalize=True, padding="replicate")
    assert np.abs(r.image.astype(int) - cv2.blur(SMALL, (3, 3), borderType=cv2.BORDER_REPLICATE).astype(int)).max() <= 1
    assert run("kernel_filter", data.astronaut()[:50, :50], preset="sobel_x", mode="convolution", scale="offset").image.shape == (50, 50, 3)
    assert parse_kernel("1,2;3,4\n5 6").shape == (3, 2)
    for bad in ("", "1 2; 3", "a b", " ; "):
        with pytest.raises(ParamError):
            parse_kernel(bad)
    with pytest.raises(ParamError):
        parse_kernel(";".join(["1 " * 40] * 2))


def test_step_by_step_demo_matches_full_filter():
    r = run("kernel_step_demo", SMALL, preset="gauss3", mode="convolution", padding="mirror", x=0, y=0, normalize=False)
    assert r.metrics["Matches full filter"] is True and len(r.tables) == 4
    r2 = run("kernel_step_demo", SMALL, preset="sobel_x", mode="correlation", padding="zero", x=30, y=20)
    assert r2.metrics["Matches full filter"] is True
    with pytest.raises(ParamError):
        run("kernel_step_demo", SMALL, x=999, y=0)


def test_separable_filters():
    r = run("separable_filter", SMALL, kind="gaussian", size=9, sigma=2.0)
    assert float(r.metrics["Max |2-D − separable|"]) < 1e-9 and r.metrics["Multiplications per pixel (separable)"] == 18
    assert float(run("separable_filter", SMALL, kind="sobel_x", size=3).metrics["Max |2-D − separable|"]) < 1e-9
    assert float(run("separable_filter", SMALL, kind="custom", custom="1 2 1; 2 4 2; 1 2 1").metrics["Max |2-D − separable|"]) < 1e-9
    with pytest.raises(ParamError):
        run("separable_filter", SMALL, kind="custom", custom="1 0 0; 0 1 0; 0 0 1")             # rank 3


def test_gaussian_matches_opencv():
    for n, s in ((5, 0.0), (7, 1.5), (3, 0.8)):
        mine = run("gaussian_filter", CAM, size=n, sigma=s, padding="mirror").image
        ref = cv2.GaussianBlur(CAM, (n, n), s)
        assert np.abs(mine.astype(int) - ref.astype(int)).max() <= 1
    assert abs(gaussian_kernel_1d(9, 2.0).sum() - 1) < 1e-12


def test_box_weighted_and_color():
    mine = run("box_filter", CAM, size=5, padding="replicate").image
    assert np.abs(mine.astype(int) - cv2.blur(CAM, (5, 5), borderType=cv2.BORDER_REPLICATE).astype(int)).max() <= 1
    col = data.astronaut()[:60, :70]
    assert run("box_filter", col, size=3).image.shape == col.shape and run("weighted_filter", col).image.shape == col.shape
    assert run("box_filter", CAM, size=21).image.shape == CAM.shape
    flat = np.full((20, 20), 90, np.uint8)
    assert np.array_equal(run("weighted_filter", flat, preset="w5").image, flat)
    with pytest.raises(ParamError):
        run("weighted_filter", flat, preset="custom", custom="-1 -1; -1 -1")


def test_order_filters_match_opencv():
    assert np.array_equal(run("order_filter", CAM, kind="median", size=5, padding="replicate").image, cv2.medianBlur(CAM, 5))
    k = np.ones((3, 3), np.uint8)
    assert np.array_equal(run("order_filter", CAM, kind="min", size=3, padding="replicate").image, cv2.erode(CAM, k, borderType=cv2.BORDER_REPLICATE))
    assert np.array_equal(run("order_filter", CAM, kind="max", size=3, padding="replicate").image, cv2.dilate(CAM, k, borderType=cv2.BORDER_REPLICATE))
    img = np.array([[10, 20], [30, 200]], np.uint8)
    assert run("order_filter", img, kind="midpoint", size=3).image[0, 0] == 105
    assert run("order_filter", data.astronaut()[:40, :40], kind="median").image.shape == (40, 40, 3)


def test_noise_and_removal():
    noisy = run("add_noise", CAM, kind="salt_pepper", density=0.1, seed=3)
    changed = (noisy.image != CAM).mean()
    assert 0.07 < changed < 0.11 and set(np.unique(noisy.image[noisy.image != CAM])) <= {0, 255}
    assert np.array_equal(noisy.image, run("add_noise", CAM, kind="salt_pepper", density=0.1, seed=3).image)       # seed reproducible
    g = run("add_noise", CAM, kind="gaussian", mean=0, std=10, seed=1).image
    assert 8 < (g.astype(float) - CAM).std() < 12
    assert run("add_noise", CAM, kind="uniform", std=10).image.shape == CAM.shape
    r = run("salt_pepper_removal", CAM, add=True, density=0.1, apply_filter="median3")
    assert r.metrics["Best filter"].startswith("Median")
    rows = {row[0]: float(row[2].split()[0]) for row in r.tables[0]["rows"]}
    assert rows["Median 3×3"] > rows["Mean 3×3"] + 3 and rows["Median 3×3"] > rows["Noisy image (no filter)"] + 8
    assert run("salt_pepper_removal", CAM, add=False).metrics.get("Note")


def test_bilateral_and_canny():
    assert run("bilateral_filter", data.astronaut()[:80, :80]).image.shape == (80, 80, 3)
    assert np.array_equal(run("canny_edges", CAM, low=100, high=200).image, cv2.Canny(CAM, 100, 200))
    with pytest.raises(ParamError):
        run("canny_edges", CAM, low=300, high=100)


def test_sobel_matches_opencv_and_edges_detected():
    from backend.algorithms.spatial_filters import gradients
    gx, gy = gradients(CAM, "sobel", "mirror")
    assert np.abs(gx - cv2.Sobel(CAM, cv2.CV_64F, 1, 0, ksize=3)).max() < 1e-9 and np.abs(gy - cv2.Sobel(CAM, cv2.CV_64F, 0, 1, ksize=3)).max() < 1e-9
    step = np.zeros((20, 20), np.uint8); step[:, 10:] = 200
    gx, gy = gradients(step, "prewitt", "replicate")
    assert gx[10, 9] == 600 and gx[10, 10] == 600 and abs(gy).max() == 0          # vertical edge: only Gx responds
    for op in ("sobel", "prewitt", "roberts", "scharr"):
        for show in ("magnitude", "gx", "gy", "direction"):
            assert run("gradient_edges", data.astronaut()[:60, :60], operator=op, show=show).image.shape[:2] == (60, 60)
    t = run("gradient_edges", CAM, threshold=30).image
    assert set(np.unique(t)) <= {0, 255}


def test_laplacian_and_sharpening():
    step = np.zeros((20, 20), np.uint8); step[:, 10:] = 100
    lap = run("laplacian_edges", step, kernel="4", show="signed").image.astype(int) - 128
    assert lap[10, 9] == 100 and lap[10, 10] == -100 and lap[10, 3] == 0            # + / − on the two sides, 0 in flat regions
    sh = run("laplacian_sharpen", step, kernel="4", strength=1.0).image
    assert sh[10, 9] == 0 and sh[10, 10] == 200 and sh[10, 0] == 0 and sh[10, 15] == 100      # f − ∇²f overshoots at the edge
    flat = np.full((10, 10), 77, np.uint8)
    assert np.array_equal(run("laplacian_sharpen", flat).image, flat)
    assert run("laplacian_edges", CAM, kernel="8").image.shape == CAM.shape


def test_unsharp_and_high_boost_relation():
    a = run("unsharp_mask", CAM, sigma=2.0, amount=1.0).image.astype(int)
    b = run("high_boost", CAM, sigma=2.0, A=2.0).image.astype(int)                   # A·f − blur = f + (f − blur) when A=2
    assert np.abs(a - b).max() <= 1
    assert run("unsharp_mask", CAM, amount=0).image.tolist() == CAM.tolist()
    assert run("unsharp_mask", CAM, amount=2.0).image.std() > CAM.std()
    hp = np.clip(CAM.astype(int) - cv2.GaussianBlur(CAM, (0, 0), 2.0).astype(int), 0, 255)            # A = 1 -> pure high-pass detail
    assert np.abs(run("high_boost", CAM, A=1.0).image.astype(int) - hp).max() <= 1
    assert run("high_boost", data.astronaut()[:50, :50]).image.shape == (50, 50, 3)


# ---------------------------------------------------------------- Module 15
def test_log_transform():
    g = np.array([[0, 10, 100, 255]], np.uint8)
    out = run("log_transform", g, c_mode="auto").image
    assert out[0, 0] == 0 and out[0, 3] == 255 and out[0, 1] == round(255 / np.log(256) * np.log(11))
    assert run("log_transform", g, c_mode="manual", c=20).image[0, 1] == round(20 * np.log(11))
    assert run("log_transform", g, kind="inverse").image[0, 3] == 255


def test_gamma():
    g = np.array([[0, 64, 128, 255]], np.uint8)
    assert np.array_equal(run("gamma_correction", g, gamma=1.0).image, g)
    assert run("gamma_correction", g, gamma=0.5).image[0, 2] == round(255 * (128 / 255) ** 0.5)
    assert run("gamma_correction", g, gamma=2.0).image[0, 1] == round(255 * (64 / 255) ** 2)
    assert run("gamma_correction", CAM, gamma=0.4).image.mean() > CAM.mean() > run("gamma_correction", CAM, gamma=2.5).image.mean()
    from backend.registry import OPERATIONS
    assert OPERATIONS["gamma_correction"].live


def test_piecewise_and_stretch():
    g = np.array([[0, 35, 70, 125, 255]], np.uint8)
    out = run("piecewise_linear", g, points="0,0; 70,30; 180,220; 255,255").image[0].tolist()
    assert out == [0, 15, 30, round(30 + (125 - 70) * 190 / 110), 255]
    assert run("piecewise_linear", np.array([[100, 200]], np.uint8), points="100,50; 200,250").image.tolist() == [[50, 250]]
    for bad in ("0,0", "0,0; 300,5", "10,10; 10,20", "a,b; 1,2", "1,2,3; 4,5"):
        with pytest.raises(ParamError):
            run("piecewise_linear", g, points=bad)
    cs = run("contrast_stretch_points", g, r1=70, s1=20, r2=180, s2=235).image
    assert cs[0, 2] == 20 and cs[0, 4] == 255
    with pytest.raises(ParamError):
        run("contrast_stretch_points", g, r1=100, r2=50)
    assert run("piecewise_linear", data.astronaut()[:20, :20]).image.shape == (20, 20, 3)


def test_threshold_and_level_slicing():
    g = np.array([[10, 100, 150, 200]], np.uint8)
    assert run("intensity_threshold", g, t=120, mode="binary").image.tolist() == [[0, 0, 255, 255]]
    assert run("intensity_threshold", g, t=120, mode="tozero").image.tolist() == [[0, 0, 150, 200]]
    assert run("intensity_threshold", g, t=120, mode="truncate").image.tolist() == [[10, 100, 120, 120]]
    assert run("level_slicing", g, low=100, high=160, highlight=255, background="retain").image.tolist() == [[10, 255, 255, 200]]
    assert run("level_slicing", g, low=100, high=160, highlight=255, background="suppress", bg_value=5).image.tolist() == [[5, 255, 255, 5]]
    with pytest.raises(ParamError):
        run("level_slicing", g, low=200, high=100)
    assert run("level_slicing", data.astronaut()[:20, :20]).image.ndim == 2


def test_bit_planes():
    r = run("bit_plane_slicing", CAM)
    assert np.array_equal(r.image, CAM) and len(r.panels) == 8
    planes = [(CAM >> k) & 1 for k in range(8)]
    assert np.array_equal(sum(pl.astype(int) << k for k, pl in enumerate(planes)), CAM)                # planes add up to the image
    assert np.array_equal(r.panels[0]["image"], (planes[7] * 255).astype(np.uint8))                    # first panel = bit 7
    no_low = run("bit_plane_slicing", CAM, bit0=False, bit1=False, bit2=False).image
    assert np.array_equal(no_low, CAM & 0xF8)
    top = run("bit_plane_slicing", CAM, **{f"bit{k}": k >= 6 for k in range(8)}).image
    assert np.array_equal(top, CAM & 0xC0)
    assert run("bit_plane_slicing", data.astronaut()[:20, :20], bit7=False).image.shape == (20, 20, 3)
