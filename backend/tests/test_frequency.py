"""Modules 12 and 16."""
import numpy as np
import pytest
from skimage import data

from backend.algorithms.frequency import (build_mask, dft1_definition, dft2_definition, dft_matrix, distance_grid, filter_gray,
                                          idft1_definition, idft2_definition)
from backend.registry import ParamError
from .helpers import run

CAM = data.camera()[:128, :128]
SHAPE = (101, 128)                                                     # odd and even sizes on purpose


@pytest.mark.parametrize("shape", ["ideal", "butterworth", "gaussian"])
def test_lowpass_highpass_complementary(shape):
    lp = build_mask("lowpass", shape, SHAPE, 20, 3)
    hp = build_mask("highpass", shape, SHAPE, 20, 3)
    assert np.allclose(lp + hp, 1.0) and lp.min() >= 0 and lp.max() <= 1
    assert lp[SHAPE[0] // 2, SHAPE[1] // 2] == 1.0 and hp[SHAPE[0] // 2, SHAPE[1] // 2] == 0.0       # DC passes LP, blocked by HP


@pytest.mark.parametrize("shape", ["ideal", "butterworth", "gaussian"])
def test_band_masks(shape):
    rej = build_mask("bandreject", shape, (129, 129), 30, 2, 10)
    bp = build_mask("bandpass", shape, (129, 129), 30, 2, 10)
    assert np.allclose(rej + bp, 1.0)
    assert rej[64, 64] > 0.99                                                     # DC untouched by band-reject
    assert rej[64, 64 + 30] < 0.01                                                # centre of the rejected ring
    assert rej[64, 64 + 60] > 0.9 and rej[64, 64 + 3] > 0.9                       # far from the ring
    assert np.all(np.isfinite(rej))


def test_mask_values_exact():
    D = distance_grid(11, 11)
    assert D[5, 5] == 0 and D[5, 8] == 3 and D[8, 9] == 5
    ideal = build_mask("lowpass", "ideal", (11, 11), 3)
    assert ideal[5, 8] == 1 and ideal[5, 9] == 0
    assert abs(build_mask("lowpass", "butterworth", (11, 11), 3, 2)[5, 8] - 0.5) < 1e-12     # H = 0.5 at D = D0
    assert abs(build_mask("lowpass", "gaussian", (11, 11), 3)[5, 8] - np.exp(-0.5)) < 1e-12
    b1, b4 = (build_mask("lowpass", "butterworth", (11, 11), 3, n)[5, 10] for n in (1, 4))
    assert b4 < b1                                                                  # higher order = sharper cut-off


def test_identity_filter_reconstructs():
    out, F, H, G = filter_gray(CAM, "lowpass", "ideal", 10_000, 2, 10)
    assert np.abs(out - CAM).max() < 1e-9 and np.allclose(H, 1)
    out2, *_ = filter_gray(CAM, "lowpass", "ideal", 10_000, 2, 10, pad=True)
    assert out2.shape == CAM.shape and np.abs(out2 - CAM).max() < 1e-9


def test_filtering_removes_the_right_frequencies():
    n = 128
    x = np.arange(n)
    low = 50 * np.sin(2 * np.pi * 4 * x / n)[None, :] * np.ones((n, 1))
    high = 30 * np.sin(2 * np.pi * 40 * x / n)[None, :] * np.ones((n, 1))
    img = (128 + low + high).astype(np.uint8)
    lp, *_ = filter_gray(img, "lowpass", "gaussian", 12, 2, 10)
    assert np.abs((lp - 128) - low).max() < 4                                       # only the slow sine remains
    hp, *_ = filter_gray(img, "highpass", "gaussian", 12, 2, 10)
    assert np.abs(hp - high).max() < 6 and abs(hp.mean()) < 1e-6                     # high-pass kills DC (mean)
    br, *_ = filter_gray(img, "bandreject", "gaussian", 40, 2, 10)
    assert np.abs((br - 128) - low).max() < 6                                        # sine at radius 40 rejected
    bp, *_ = filter_gray(img, "bandpass", "gaussian", 40, 2, 10)
    assert np.abs(bp - high).max() < 6


def test_freq_filter_operation_variants():
    col = data.astronaut()[:100, :120]
    for kind in ("lowpass", "highpass", "bandreject", "bandpass"):
        for shape in ("ideal", "butterworth", "gaussian"):
            r = run("freq_filter", col, kind=kind, shape=shape, cutoff=25, width=12)
            assert r.image.shape == col.shape and len(r.panels) == 4 and r.image.dtype == np.uint8
    r = run("freq_filter", CAM, kind="lowpass", shape="ideal", cutoff=1500)
    assert float(r.metrics["Energy kept"].split()[0]) > 99.99 and np.array_equal(r.image, CAM)
    blur = run("freq_filter", CAM, kind="lowpass", shape="gaussian", cutoff=15).image
    assert blur.std() < CAM.std() and abs(blur.mean() - CAM.mean()) < 1
    assert run("freq_filter", CAM, pad=True).metrics["Spectrum size"] == "256×256"
    big = run("freq_filter", np.zeros((1100, 1000), np.uint8), pad=True)
    assert "skipped" in big.message


def test_dft_definition_matches_fft():
    f = np.random.default_rng(0).random((12, 20))
    assert np.abs(dft2_definition(f) - np.fft.fft2(f)).max() < 1e-9
    assert np.abs(idft2_definition(dft2_definition(f)).real - f).max() < 1e-12
    x = np.random.default_rng(1).random(37)
    assert np.abs(dft1_definition(x) - np.fft.fft(x)).max() < 1e-10 and np.abs(idft1_definition(dft1_definition(x)).real - x).max() < 1e-12
    W = dft_matrix(8)
    assert np.allclose(W @ np.conj(W).T, 8 * np.eye(8))                              # orthogonal up to scale N


def test_dft2_operation():
    r = run("dft_2d", CAM, method="fft")
    assert len(r.panels) == 8 and r.metrics["Reconstruction exact (tol 1e-6)"] is True
    assert abs(float(r.metrics["DC / (M·N) = mean intensity"].split()[0]) - CAM.mean()) < 1e-3
    a, b = r.metrics["Parseval Σ|f|² = Σ|F|²/MN"].split(" = ")
    assert abs(float(a) - float(b)) / float(a) < 1e-9
    d = run("dft_2d", data.camera(), method="definition")
    assert d.message and float(d.metrics["Max |DFT(definition) − FFT|"]) < 1e-6 and d.metrics["Size M×N"] == "128×128"
    s = np.zeros((16, 16), np.uint8); s[8, 8] = 255
    ref = np.fft.fft2(s.astype(float))
    assert np.allclose(np.abs(ref), 255)                                            # impulse -> flat spectrum
    assert run("dft_2d", data.astronaut()[:64, :64]).metrics["Size M×N"] == "64×64"


def test_dft1_operation():
    for src in ("row", "col", "sines", "square"):
        r = run("dft_1d", CAM, source=src, index=5, n=64)
        assert float(r.metrics["Max |DFT − FFT|"]) < 1e-8 and float(r.metrics["Max |x − IDFT(X)|"]) < 1e-8 and len(r.panels) == 3
    r = run("dft_1d", CAM, source="sines", n=64, f1=3, f2=10)
    mags = [float(row[3]) for row in r.tables[0]["rows"]]
    assert abs(mags[3] - 100 * 32) < 1e-6 and abs(mags[10] - 50 * 32) < 1e-6 and mags[0] < 1e-8      # peaks exactly at k = 3 and 10
    with pytest.raises(ParamError):
        run("dft_1d", CAM, source="row", index=5000)
