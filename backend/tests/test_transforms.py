"""Modules 13, 17, 18, 19 - against scipy / cv2 / closed-form values."""
import cv2
import numpy as np
import pytest
from scipy import fft as sfft
from skimage import data

from backend.algorithms.dct import (JPEG_CHROMA, JPEG_LUMA, block_dct, block_idct, dct_matrix, scaled_qtable, to_blocks, zigzag_order)
from backend.algorithms.pca import extract_patches, klt
from backend.algorithms.walsh_hadamard import fwht, hadamard_matrix, sequency, walsh_matrix, walsh_order
from backend.algorithms.wavelets import dwt2, haar_step, haar_unstep, idwt2, wavedec1, wavedec2, waverec1, waverec2
from backend.registry import ParamError
from .helpers import run

CAM = data.camera()
SM = CAM[:96, :128]


# ------------------------------------------------------------------ Module 13
def test_haar_1d_hand_values():
    a, d = haar_step(np.array([4.0, 6, 10, 12, 14, 14, 16, 16]), 0)
    assert np.allclose(a, np.array([10, 22, 28, 32]) / np.sqrt(2)) and np.allclose(d, np.array([-2, -2, 0, 0]) / np.sqrt(2))
    assert np.allclose(haar_unstep(a, d, 0), [4, 6, 10, 12, 14, 14, 16, 16])


def test_haar_2d_properties():
    flat = np.full((8, 8), 50.0)
    LL, LH, HL, HH = dwt2(flat)
    assert np.allclose(LL, 100) and np.allclose(LH, 0) and np.allclose(HL, 0) and np.allclose(HH, 0)      # LL = 2·mean
    horiz = np.zeros((8, 8)); horiz[3:, :] = 100                                  # horizontal edge between rows 2|3 (splits a pair)
    _, LH, HL, HH = dwt2(horiz)
    assert np.abs(LH).max() > 0 and np.abs(HL).max() == 0                         # horizontal edge → LH only
    vert = np.zeros((8, 8)); vert[:, 3:] = 100                                    # vertical edge between columns 2|3
    _, LH, HL, HH = dwt2(vert)
    assert np.abs(HL).max() > 0 and np.abs(LH).max() == 0                         # vertical edge → HL only
    checker = (np.indices((8, 8)).sum(axis=0) % 2) * 100.0
    assert np.abs(dwt2(checker)[3]).max() > 0                                     # checkerboard → diagonal detail


def test_haar_exact_reconstruction_and_parseval():
    for shape in ((64, 64), (63, 77), (31, 50)):
        a = np.random.default_rng(0).random(shape) * 255
        for levels in (1, 2, 3, 4):
            approx, det, shapes = wavedec2(a, levels)
            assert np.abs(waverec2(approx, det, shapes) - a).max() < 1e-9
    a = np.random.default_rng(1).random((64, 64))
    approx, det, _ = wavedec2(a, 3)
    assert abs((approx ** 2).sum() + sum((b ** 2).sum() for bands in det for b in bands) - (a ** 2).sum()) < 1e-8
    x = np.random.default_rng(2).random(37)
    ap, ds, ln = wavedec1(x, 3)
    assert np.abs(waverec1(ap, ds, ln) - x).max() < 1e-12


def test_haar_2d_operation():
    r = run("haar_2d", CAM, levels=3)
    assert float(r.metrics["Max |f − inverse(forward(f))| (exact)"]) < 1e-9 and r.metrics["PSNR of reconstruction"].startswith("∞")
    assert len(r.panels) == 1 + 3 * 3 + 1 and r.image.shape == CAM.shape
    assert np.array_equal(r.image, CAM)                                           # exact mode returns the original
    assert run("haar_2d", CAM, levels=2, output="pyramid").image.shape == CAM.shape
    assert run("haar_2d", CAM, levels=2, output="approximation").image.shape == (128, 128)
    ap = run("haar_2d", CAM, levels=2, reconstruct="approx_only").image
    assert ap.std() < CAM.std() and abs(float(ap.mean()) - float(CAM.mean())) < 1
    t_low = run("haar_2d", CAM, levels=2, reconstruct="threshold", threshold=5)
    t_high = run("haar_2d", CAM, levels=2, reconstruct="threshold", threshold=60)
    p_low, p_high = (float(x.metrics["PSNR of reconstruction"].split()[0]) for x in (t_low, t_high))
    assert p_low > p_high > 15
    col = data.astronaut()[:101, :75]
    assert run("haar_2d", col, levels=3).image.shape == col.shape and np.array_equal(run("haar_2d", col, levels=3).image, col)


def test_haar_1d_operation():
    for src in ("row", "col", "sines", "step"):
        r = run("haar_1d", CAM, source=src, index=3, n=64, levels=3)
        assert float(r.metrics["Max |x − inverse(forward(x))|"]) < 1e-9 and len(r.panels) == 2 + 3
    with pytest.raises(ParamError):
        run("haar_1d", CAM, source="col", index=99999)


# ------------------------------------------------------------------ Module 17
def test_hadamard_matrices():
    assert hadamard_matrix(2).tolist() == [[1, 1], [1, -1]]
    assert hadamard_matrix(4).tolist() == [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]
    for n in (2, 4, 8, 16, 64):
        H = hadamard_matrix(n)
        assert np.array_equal(H @ H.T, n * np.eye(n)) and np.array_equal(H, H.T)
    with pytest.raises(ParamError):
        hadamard_matrix(6)


def test_walsh_sequency_ordering():
    W = walsh_matrix(8)
    assert [sequency(r) for r in W] == list(range(8))
    assert np.array_equal(W @ W.T, 8 * np.eye(8))
    for k in range(8):                                                           # even sequency symmetric, odd antisymmetric
        assert np.array_equal(W[k], W[k][::-1] if k % 2 == 0 else -W[k][::-1])
    assert walsh_order(4).tolist() == [0, 2, 3, 1]                               # H4 row sequencies are 0,3,1,2


def test_fwht_equals_matrix_and_is_involution():
    for n in (2, 8, 32):
        x = np.random.default_rng(n).random((5, n))
        assert np.abs(fwht(x) - x @ hadamard_matrix(n).T).max() < 1e-9
        assert np.abs(fwht(fwht(x)) / n - x).max() < 1e-12
    a = np.random.default_rng(0).random((8, 8))
    assert np.abs(fwht(fwht(a, 0), 1) - hadamard_matrix(8) @ a @ hadamard_matrix(8)).max() < 1e-9
    with pytest.raises(ParamError):
        fwht(np.ones(6))


def test_walsh_1d_operation():
    r = run("walsh_1d", CAM, values="4 2 2 4 6 8 8 6", kind="hadamard")
    assert float(r.metrics["Max |matrix − fast|"]) < 1e-12 and float(r.metrics["Max |x − inverse|"]) < 1e-12
    assert abs(float(r.tables[0]["rows"][0][2]) - 5.0) < 1e-9                    # X[0] = mean = 40/8
    assert float(run("walsh_1d", CAM, values="1,2,3,4", kind="walsh").metrics["Max |matrix − fast|"]) < 1e-12
    for bad in ("1 2 3", "a b", "5"):
        with pytest.raises(ParamError):
            run("walsh_1d", CAM, values=bad)


def test_hadamard_matrix_operation():
    r = run("hadamard_walsh_matrix", CAM, n="16")
    assert r.metrics["H·Hᵀ = N·I"] is True and r.metrics["Walsh sequencies are 0…N−1 in order"] is True and r.metrics["Even-sequency rows symmetric / odd antisymmetric"] is True
    assert len(r.tables[0]["rows"]) == 16 and run("hadamard_walsh_matrix", CAM, n="64").image is None


@pytest.mark.parametrize("kind", ["hadamard", "walsh"])
def test_walsh_hadamard_image(kind):
    fast = run("walsh_hadamard_image", SM, kind=kind, block="8", engine="fast", keep=100)
    mat = run("walsh_hadamard_image", SM, kind=kind, block="8", engine="matrix", keep=100)
    assert np.array_equal(fast.image, SM) and np.array_equal(mat.image, SM)             # exact at 100 %
    assert float(fast.metrics["Max |error| (before rounding)"]) < 1e-9
    f2 = run("walsh_hadamard_image", SM, kind=kind, block="16", engine="fast", keep=10)
    m2 = run("walsh_hadamard_image", SM, kind=kind, block="16", engine="matrix", keep=10)
    assert np.array_equal(f2.image, m2.image)                                            # both algorithms agree when truncating
    assert 24 < float(f2.metrics["PSNR"].split()[0]) < 60
    p5 = float(run("walsh_hadamard_image", SM, kind=kind, block="8", keep=5).metrics["PSNR"].split()[0])
    p30 = float(run("walsh_hadamard_image", SM, kind=kind, block="8", keep=30).metrics["PSNR"].split()[0])
    assert p30 > p5


def test_walsh_hadamard_odd_size_and_color():
    col = data.astronaut()[:75, :93]
    assert np.array_equal(run("walsh_hadamard_image", col, block="16", keep=100).image, col)


# ------------------------------------------------------------------ Module 18
def test_dct_matrix_matches_scipy_and_opencv():
    for n in (4, 8, 16):
        C = dct_matrix(n)
        assert np.allclose(C @ C.T, np.eye(n))
        b = np.random.default_rng(n).random((n, n))
        assert np.abs(C @ b @ C.T - sfft.dctn(b, norm="ortho")).max() < 1e-12
    b8 = np.random.default_rng(1).random((8, 8)).astype(np.float32)
    assert np.abs(dct_matrix(8) @ b8 @ dct_matrix(8).T - cv2.dct(b8)).max() < 1e-5
    c = dct_matrix(8)
    assert abs(c[0, 0] - np.sqrt(1 / 8)) < 1e-12 and abs(c[1, 0] - np.sqrt(2 / 8) * np.cos(np.pi / 16)) < 1e-12


def test_dc_coefficient_and_block_roundtrip():
    blocks, shape = to_blocks(SM, 8)
    C = dct_matrix(8)
    coef = block_dct(blocks, C)
    assert np.abs(coef[:, :, 0, 0] - 8 * blocks.mean(axis=(2, 3))).max() < 1e-9          # DC = N·mean for orthonormal 2-D DCT
    assert np.abs(block_idct(coef, C) - blocks).max() < 1e-9


def test_quantisation_tables_and_zigzag():
    assert np.array_equal(scaled_qtable(JPEG_LUMA, 50, 8), JPEG_LUMA)                    # quality 50 = the standard table
    assert (scaled_qtable(JPEG_LUMA, 100, 8) == 1).all()
    assert scaled_qtable(JPEG_LUMA, 10, 8).mean() > scaled_qtable(JPEG_LUMA, 90, 8).mean()
    assert scaled_qtable(JPEG_LUMA, 50, 16).shape == (16, 16) and JPEG_CHROMA[0, 0] == 17 and JPEG_CHROMA[7, 7] == 99
    assert zigzag_order(4)[:7] == [(0, 0), (0, 1), (1, 0), (2, 0), (1, 1), (0, 2), (0, 3)]
    assert len(set(zigzag_order(8))) == 64


def test_dct_compress_operation():
    ll = run("dct_compress", SM, block="8", quantize=False)
    assert np.array_equal(ll.image, SM) and float(ll.metrics["Max |error| before rounding (luma)"]) < 1e-9
    prev = None
    for q in (95, 50, 10):
        r = run("dct_compress", SM, block="8", quality=q)
        ps = float(r.metrics["PSNR"].split()[0])
        ent = float(r.metrics["Entropy of quantised coefficients"].split()[0])
        if prev:
            assert ps < prev[0] and ent < prev[1]                                         # stronger quantisation: worse quality, fewer bits
        prev = (ps, ent)
    k90 = int(run("dct_compress", CAM, block="8").metrics["Coefficients for 90 % / 99 % of the energy (of 64)"].split(" / ")[0])
    assert k90 <= 6                                                                       # energy compaction on a natural image
    for n in ("4", "16", "32"):
        assert run("dct_compress", SM, block=n).image.shape == SM.shape
    flat = run("dct_compress", SM, table="flat", flat_step=200)
    assert float(flat.metrics["Zero coefficients after quantisation (luma)"].split()[0]) > 90
    col = data.astronaut()[:90, :70]
    rc = run("dct_compress", col, quality=75)
    assert rc.image.shape == col.shape and float(rc.metrics["PSNR"].split()[0]) > 28
    assert np.abs(run("dct_compress", col, quantize=False).image.astype(int) - col).max() <= 1


# ------------------------------------------------------------------ Module 19
def test_klt_matches_numpy():
    X = np.random.default_rng(0).normal(size=(500, 6)) @ np.random.default_rng(1).normal(size=(6, 6))
    mu, C, vals, V = klt(X)
    assert np.abs(C - np.cov(X.T)).max() < 1e-10 and np.abs(mu - X.mean(axis=0)).max() < 1e-12
    assert np.abs(vals - np.sort(np.linalg.eigvalsh(np.cov(X.T)))[::-1]).max() < 1e-9
    assert np.abs(C @ V - V * vals).max() < 1e-9 and np.allclose(V.T @ V, np.eye(6))
    Y = (X - mu) @ V
    Cy = np.cov(Y.T)
    assert np.abs(Cy - np.diag(vals)).max() < 1e-8                                       # decorrelated, variances = eigenvalues
    assert abs(vals.sum() - np.trace(C)) < 1e-9                                         # total variance preserved


def test_patch_extraction_roundtrip():
    from backend.algorithms.pca import assemble_patches
    X, hw = extract_patches(SM[:, :], 8)
    assert X.shape == (12 * 16, 64) and np.array_equal(assemble_patches(X, 8, hw, SM), SM)
    X2, hw2 = extract_patches(CAM[:101, :90], 8)
    assert hw2 == (96, 88)


def test_pca_operation_patches():
    full = run("pca_klt", SM, mode="patches", patch=4, k=16)
    assert np.abs(full.image.astype(int) - SM).max() <= 1 and full.metrics["Variance retained"].startswith("100")
    psnrs = [float(run("pca_klt", SM, patch=8, k=k).metrics["PSNR"].split()[0]) for k in (1, 4, 16)]
    assert psnrs[0] < psnrs[1] < psnrs[2]
    r = run("pca_klt", SM, patch=8, k=8)
    assert float(r.metrics["Variance retained"].split()[0]) > 90 and float(r.metrics["Decorrelation: max |off-diagonal| / max diagonal of Cov(y)"]) < 1e-8
    assert r.tables[0]["rows"][0][3] == r.tables[0]["rows"][0][2]                         # cumulative = share for PC 1
    assert "reduced" in run("pca_klt", SM, patch=4, k=100).message
    with pytest.raises(ParamError):
        run("pca_klt", np.zeros((5, 5), np.uint8), patch=8)
    col = data.astronaut()[:70, :90]
    assert run("pca_klt", col, patch=8, k=4).image.shape == col.shape


def test_pca_operation_color():
    col = data.astronaut()[:128, :128]
    r3 = run("pca_klt", col, mode="color", k=3)
    assert np.abs(r3.image.astype(int) - col).max() <= 1
    r1 = run("pca_klt", col, mode="color", k=1)
    assert float(r1.metrics["PSNR"].split()[0]) > 20 and float(r1.metrics["Variance retained"].split()[0]) > 80
    assert len(r1.panels) == 5
    assert "colour image" in run("pca_klt", CAM[:64, :64], mode="color").message
