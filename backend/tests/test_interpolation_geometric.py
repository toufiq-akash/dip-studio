"""Modules 4 and 20 - own interpolation / warping versus cv2 and hand-computed slide values."""
import cv2
import numpy as np
import pytest
from skimage import data

from backend.algorithms.geometric import build_affine, warp
from backend.algorithms.interpolation import resize_custom, sample_points
from backend.registry import ParamError
from .helpers import run

CAM = data.camera()
SMALL = np.array([[10, 20], [30, 40]], np.uint8)


@pytest.mark.parametrize("scale", [(2.0, 2.0), (0.5, 0.5), (1.7, 0.6), (3.0, 3.0)])
def test_matches_opencv(scale):
    a = CAM[:120, :160]
    w, h = round(160 * scale[0]), round(120 * scale[1])
    assert np.array_equal(resize_custom(a, w, h, "nearest", "opencv"), cv2.resize(a, (w, h), interpolation=cv2.INTER_NEAREST))
    d_lin = np.abs(resize_custom(a, w, h, "bilinear").astype(int) - cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR).astype(int))
    d_cub = np.abs(resize_custom(a, w, h, "bicubic").astype(int) - cv2.resize(a, (w, h), interpolation=cv2.INTER_CUBIC).astype(int))
    assert d_lin.max() <= 1 and d_cub.max() <= 3 and d_cub.mean() < 0.3


def test_slide_examples():
    assert resize_custom(SMALL, 4, 4, "bilinear", "topleft").tolist() == [[10, 15, 20, 20], [20, 25, 30, 30], [30, 35, 40, 40], [30, 35, 40, 40]]
    assert resize_custom(SMALL, 3, 3, "bilinear", "align_corners").tolist() == [[10, 15, 20], [20, 25, 30], [30, 35, 40]]


def test_color_and_dimensions_via_operation():
    col = data.astronaut()[:100, :150]
    r = run("resize", col, mode="factor", fx=2, fy=0.5, method="bicubic")
    assert r.image.shape == (50, 300, 3)
    assert run("resize", col, mode="size", width=77, height=33, method="nearest").image.shape == (33, 77, 3)
    with pytest.raises(ParamError):
        run("resize", col, mode="size", width=8000, height=8000)


def test_identity_resize_is_exact():
    for m in ("nearest", "bilinear", "bicubic"):
        assert np.array_equal(resize_custom(CAM, 512, 512, m), CAM)


def test_compare_tool():
    r = run("interpolation_compare", CAM, factor=4, size=20)
    assert len(r.panels) == 7 and all("PSNR" in k or "Mean" in k for k in r.metrics)
    assert r.metrics["Bilinear: PSNR vs cv2.resize"] != "" and r.tables[0]["rows"][-1][0] == "Result"


def test_sample_points_integer_coordinates_exact():
    ys, xs = np.mgrid[0:10, 0:12].astype(float)
    for m in ("nearest", "bilinear", "bicubic"):
        assert np.array_equal(sample_points(CAM[:10, :12], ys, xs, m), CAM[:10, :12])


def test_rotation_90_equals_rot90():
    sq = CAM[:101, :101]
    M = build_affine(101, 101, 1, 1, 90, 0, 0, 0, 0)
    for m in ("nearest", "bilinear"):
        out = warp(sq, M, 101, 101, m)
        assert np.abs(out.astype(int) - np.rot90(sq).astype(int)).max() <= 1       # counter-clockwise


def test_rotation_matches_opencv():
    a = CAM[:200, :200]
    M = build_affine(200, 200, 1, 1, 30, 0, 0, 0, 0)
    mine = warp(a, M, 200, 200, "bilinear")
    ref = cv2.warpAffine(a, cv2.getRotationMatrix2D((99.5, 99.5), 30, 1.0), (200, 200), flags=cv2.INTER_LINEAR)
    inner = np.zeros((200, 200), bool); inner[50:150, 50:150] = True
    assert np.abs(mine.astype(int) - ref.astype(int))[inner].mean() < 1.0


def test_affine_operation_variants():
    col = data.astronaut()[:120, :160]
    for kw in (dict(angle=0), dict(angle=45, canvas="expand"), dict(sx=2, sy=0.5, angle=0), dict(shx=0.5, angle=0),
               dict(tx=30, ty=-10, angle=0, method="nearest"), dict(angle=20, about="origin", method="bicubic")):
        r = run("affine_transform", col, **kw)
        assert r.image.dtype == np.uint8 and r.tables[0]["rows"][2][2] == "1.0000"
    ident = run("affine_transform", col, angle=0).image
    assert np.array_equal(ident, col)
    big = run("affine_transform", col, angle=45, canvas="expand").image
    assert big.shape[0] > 120 and big.shape[1] > 160
    t = run("affine_transform", CAM, angle=0, tx=10, ty=5, method="nearest").image
    assert np.array_equal(t[5:, 10:], CAM[:-5, :-10]) and (t[:5] == 0).all()
    huge = np.zeros((800, 800), np.uint8)
    with pytest.raises(ParamError):                       # 800 px · 5 = 4000 px per side -> 16 MP > limit
        run("affine_transform", huge, angle=0, sx=5, sy=5, canvas="expand")


def test_scaling_matrix_values():
    M = build_affine(100, 100, 2, 3, 0, 0, 0, 0, 0, about="origin")
    assert np.allclose(M, [[2, 0, 0], [0, 3, 0], [0, 0, 1]])
    M = build_affine(100, 100, 1, 1, 0, 0.5, 0.25, 7, 9, about="origin")
    assert np.allclose(M, [[1, 0.5, 7], [0.25, 1, 9], [0, 0, 1]])


def test_crop_flip_rotate():
    img = np.arange(60, dtype=np.uint8).reshape(6, 10)
    assert run("crop", img, x=2, y=1, width=3, height=2).image.tolist() == img[1:3, 2:5].tolist()
    assert run("crop", img, x=8, y=4, width=50, height=50).image.shape == (2, 2)
    with pytest.raises(ParamError):
        run("crop", img, x=20, y=0, width=5, height=5)
    assert np.array_equal(run("flip_rotate", img, action="flip_h").image, img[:, ::-1])
    assert np.array_equal(run("flip_rotate", img, action="rot90cw").image, np.rot90(img, -1))
    assert run("flip_rotate", img, action="rot90ccw").image.shape == (10, 6)
