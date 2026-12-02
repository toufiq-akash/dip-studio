"""Modules 3, 7, 8 - verified against the slide tables and trusted references."""
import cv2
import numpy as np
import pytest
from scipy import stats
from skimage import data

from backend.algorithms.histogram import (equalize_lut, hist256, histogram_statistics, match_histogram, tiled_equalize)
from backend.algorithms.quantization import max_lloyd, quantize_uniform
from backend.registry import ParamError
from .helpers import SLIDE_8x8, run


def test_lab_histogram_5x5():
    im = np.array([[2, 3, 4, 4, 6], [1, 2, 4, 5, 6], [1, 1, 5, 6, 6], [0, 1, 3, 3, 4], [0, 1, 2, 3, 4]], np.uint8)
    assert hist256(im)[:7].tolist() == [2, 5, 3, 4, 5, 2, 4]


def test_equalization_matches_slide_tables():
    lut = equalize_lut(hist256(SLIDE_8x8), "normalized")
    assert [lut[v] for v in (52, 55, 58, 59, 61, 68, 154)] == [0, 12, 20, 32, 53, 117, 255]
    out = run("hist_equalize", SLIDE_8x8, variant="normalized").image
    assert out[0].tolist() == [0, 12, 53, 32, 190, 53, 174, 53] and out[7].tolist() == [146, 206, 130, 117, 85, 166, 182, 215]
    basic = run("hist_equalize", SLIDE_8x8, variant="basic").image
    assert basic[0, :3].tolist() == [3, 15, 55] and basic.max() == 255          # slide "Basic" values (truncated)


def test_equalize_constant_image_safe():
    c = np.full((10, 10), 77, np.uint8)
    assert np.array_equal(run("hist_equalize", c).image, c)


def test_statistics_match_numpy_and_scipy():
    g = (np.random.default_rng(0).gamma(2.0, 30, (80, 90))).clip(0, 255).astype(np.uint8)
    s = histogram_statistics(g)
    assert abs(s["mean"] - g.mean()) < 1e-9 and abs(s["variance"] - g.var()) < 1e-7 and abs(s["std"] - g.std()) < 1e-9
    assert abs(s["skewness"] - stats.skew(g.ravel())) < 1e-6
    assert abs(s["m3"] - stats.moment(g.ravel().astype(float), 3)) < 1e-4


def test_classification():
    rng = np.random.default_rng(1)
    dark = rng.integers(0, 60, (50, 50)).astype(np.uint8)
    assert "Dark" in run("histogram_stats", dark).metrics["Classification"]
    light = rng.integers(200, 256, (50, 50)).astype(np.uint8)
    assert "Light" in run("histogram_stats", light).metrics["Classification"]
    low = rng.integers(100, 130, (50, 50)).astype(np.uint8)
    assert "Low contrast" in run("histogram_stats", low).metrics["Classification"]
    bi = np.concatenate([rng.normal(50, 8, 1500), rng.normal(200, 8, 1500)]).clip(0, 255).astype(np.uint8).reshape(50, 60)
    r = run("histogram_stats", bi).metrics["Classification"]
    assert "Bimodal" in r and "High contrast" in r
    tri = np.concatenate([rng.normal(40, 6, 1000), rng.normal(128, 6, 1000), rng.normal(215, 6, 1000)]).clip(0, 255).astype(np.uint8).reshape(50, 60)
    assert "Multimodal" in run("histogram_stats", tri).metrics["Classification"]


def test_michelson_no_overflow():
    g = np.array([[250, 10]], np.uint8)
    assert abs(run("histogram_stats", g).metrics["Michelson contrast"] - 240 / 260) < 1e-3


def test_stretch_shrink_slide():
    low = np.random.default_rng(2).integers(100, 140, (30, 30)).astype(np.uint8)
    s = run("hist_stretch", low, mode="global", clip=0)
    assert s.image.min() == 0 and s.image.max() == 255 and abs(s.metrics["α"] - 255 / (low.max() - low.min())) < 1e-3
    flat = run("hist_stretch", np.full((5, 5), 9, np.uint8))
    assert flat.image.tolist() == [[9] * 5] * 5 and flat.message
    sh = run("hist_shrink", np.array([[0, 255]], np.uint8), out_min=50, out_max=200).image
    assert sh.tolist() == [[50, 200]]
    with pytest.raises(ParamError):
        run("hist_shrink", low, out_min=200, out_max=100)
    assert run("hist_slide", np.array([[10, 250]], np.uint8), offset=20).image.tolist() == [[30, 255]]
    col = np.random.default_rng(3).integers(90, 140, (20, 20, 3)).astype(np.uint8)
    for m in ("global", "per_channel", "luminance"):
        assert run("hist_stretch", col, mode=m).image.shape == col.shape


def test_ahe_single_tile_equals_global():
    g = data.camera()[:128, :128]
    assert np.array_equal(tiled_equalize(g, 1, 1, None), equalize_lut(hist256(g), "normalized")[g])


def test_ahe_clahe_increase_local_contrast_and_clip_limits():
    moon = data.moon()
    ahe = run("ahe", moon, tiles_y=8, tiles_x=8).image
    c_open = run("clahe", moon, clip=2.0, tiles=8, engine="opencv").image
    c_own = run("clahe", moon, clip=2.0, tiles=8, engine="custom").image
    assert ahe.std() > moon.std() and c_open.std() > moon.std() and c_own.std() > moon.std()
    assert c_own.std() < ahe.std()                                    # clipping must reduce amplification
    assert np.abs(c_own.astype(int) - c_open.astype(int)).mean() < 15  # own CLAHE close to OpenCV's


def test_histogram_matching():
    cam, moon = data.camera(), data.moon()
    out = match_histogram(cam, moon)
    cdf = lambda g: np.cumsum(hist256(g)) / g.size
    assert np.abs(cdf(out) - cdf(moon)).mean() < np.abs(cdf(cam) - cdf(moon)).mean() / 5
    assert np.array_equal(match_histogram(cam, cam), cam)             # matching to itself changes nothing
    r = run("hist_match", cam, ref=moon)
    assert r.metrics["Mean |CDF gap| after"] < r.metrics["Mean |CDF gap| before"]
    col, refc = data.astronaut(), data.astronaut()[::-1, :, ::-1].copy()
    assert run("hist_match", col, ref=refc, color="per_channel").image.shape == col.shape
    assert run("hist_match", col, ref=moon).image.shape == col.shape            # colour vs gray reference
    with pytest.raises(ParamError):
        run("hist_match", cam)                                          # reference missing


def test_similarity():
    g = data.camera()
    r = run("image_similarity", g, ref=g, tolerance=0)
    assert r.metrics["Similarity"].startswith("100")
    assert run("image_similarity", g, ref=255 - g, tolerance=5).metrics["Similar pixels"] < g.size


def test_sampling_and_quantization_exact_values():
    g = data.camera()
    assert run("sampling", g, factor=4, method="grid").image.shape == (128, 128)
    assert np.array_equal(run("sampling", g, factor=4, method="grid").image, g[::4, ::4])
    assert run("sampling", g, factor=4, method="average", restore=True).image.shape == g.shape
    u2 = run("quantize_uniform", g, mode="2").image
    u3 = run("quantize_uniform", g, mode="3").image
    assert sorted(np.unique(u2)) == [0, 85, 170, 255] and sorted(np.unique(u3)) == [0, 36, 73, 109, 146, 182, 219, 255]
    assert np.array_equal(quantize_uniform(np.arange(256, dtype=np.uint8), 256), np.arange(256))     # 256 levels = identity
    assert len(np.unique(run("quantize_uniform", g, mode="custom", levels=10).image)) <= 10
    col = run("quantize_uniform", data.astronaut(), mode="2").image
    assert col.shape == (512, 512, 3) and set(np.unique(col)) <= {0, 85, 170, 255}


def test_maxlloyd_beats_uniform_on_skewed_histogram():
    rng = np.random.default_rng(5)
    g = np.concatenate([rng.normal(40, 10, 9000), rng.normal(200, 30, 1000)]).clip(0, 255).astype(np.uint8).reshape(100, 100)
    r = run("quantize_maxlloyd", g, levels=4)
    assert r.metrics["MSE (Max-Lloyd)"] < r.metrics["MSE (uniform)"]
    rec, thr, hist = max_lloyd(hist256(g), 4)
    assert np.all(np.diff(rec) > 0) and np.allclose(thr, (rec[:-1] + rec[1:]) / 2) and hist[-1] <= hist[0] + 1e-9
    assert len(np.unique(r.image)) <= 4


def test_kmeans_quantization():
    cam = run("quantize_kmeans", data.camera(), k=4)
    assert len(np.unique(cam.image)) <= 4 and cam.image.shape == (512, 512)
    col = run("quantize_kmeans", data.astronaut(), k=6).image
    assert len(np.unique(col.reshape(-1, 3), axis=0)) <= 6
    assert np.array_equal(run("quantize_kmeans", data.camera(), k=4).image, cam.image)      # deterministic
