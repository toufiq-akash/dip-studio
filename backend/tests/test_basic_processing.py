"""Module 1 + 2 tests: results are compared with hand-computed or OpenCV reference values."""
import cv2
import numpy as np
import pytest

from backend.algorithms.basic_processing import rgb_to_hsi
from backend.algorithms.image_info import describe_image, detect_type
from backend.registry import OPERATIONS, ParamError
from backend.services.processing import Context, run_operation
from backend.utils.imaging import entropy_bits
import backend.algorithms  # noqa: F401


def run(op, img, **params):
    return run_operation(op, params, img, Context())[1]


def test_grayscale_matches_opencv(color_image):
    out = run("grayscale", color_image).image
    ref = cv2.cvtColor(cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2GRAY)   # the lab's call
    assert out.shape == color_image.shape[:2] and np.array_equal(out, ref)


def test_grayscale_hand_value():
    px = np.array([[[100, 150, 200]]], dtype=np.uint8)          # slide example pixel
    assert run("grayscale", px).image[0, 0] == round(0.299 * 100 + 0.587 * 150 + 0.114 * 200)


def test_negative_is_255_minus(color_image):
    assert np.array_equal(run("negative", color_image).image, 255 - color_image)
    g = np.array([[100, 120, 130], [90, 110, 140], [80, 100, 120]], dtype=np.uint8)    # slide matrix
    assert run("negative", g).image.tolist() == [[155, 135, 125], [165, 145, 115], [175, 155, 135]]


def test_binary_manual_and_otsu():
    g = np.array([[10, 200], [128, 129]], dtype=np.uint8)
    assert run("binary", g, method="manual", threshold=128).image.tolist() == [[0, 255], [0, 255]]
    bimodal = np.concatenate([np.full(500, 40), np.full(500, 200)]).astype(np.uint8).reshape(25, 40)
    r = run("binary", bimodal, method="otsu")
    assert set(np.unique(r.image)) == {0, 255} and 40 <= r.metrics["Threshold T"] < 200


def test_binary_invert():
    g = np.array([[10, 200]], dtype=np.uint8)
    assert run("binary", g, method="manual", threshold=100, invert=True).image.tolist() == [[255, 0]]


def test_rgb_channels_and_extract(color_image):
    r = run("rgb_channels", color_image)
    assert len(r.panels) == 6
    assert np.array_equal(r.panels[1]["image"], color_image[:, :, 1])
    assert np.array_equal(run("extract_channel", color_image, channel="B").image, color_image[:, :, 2])


def test_brightness_contrast_clips():
    g = np.array([[0, 100, 200]], dtype=np.uint8)
    assert run("brightness_contrast", g, alpha=1.0, beta=-50).image.tolist() == [[0, 50, 150]]   # no abs() wrap-around
    assert run("brightness_contrast", g, alpha=2.0, beta=0).image.tolist() == [[0, 200, 255]]


def test_colormap_and_indexed_shapes(color_image):
    assert run("colormap", color_image, name="jet").image.shape == color_image.shape
    r = run("indexed_palette", color_image, colors=8)
    assert r.image.shape == color_image.shape and len(np.unique(r.image.reshape(-1, 3), axis=0)) <= 8
    assert sum(row[5] for row in r.tables[0]["rows"]) == color_image.shape[0] * color_image.shape[1]
    r2 = run("indexed_palette", color_image, colors=4, method="kmeans")
    assert len(np.unique(r2.image.reshape(-1, 3), axis=0)) <= 4


def test_local_contrast_flat_vs_edge():
    img = np.zeros((40, 40), np.uint8)
    img[:, 20:] = 255
    r = run("local_contrast", img, mode="std", window=5)
    assert r.image[20, 0] == 0 and r.image[20, 20] == 255          # flat area = 0, edge = max


def test_hsi_matches_slide_example():
    # slide: R=60,G=?  -> use pure colours with known HSI values
    red = np.array([[[255, 0, 0]]], np.uint8)
    h, s, i = rgb_to_hsi(red)
    assert round(h[0, 0]) == 0 and round(s[0, 0], 3) == 1.0 and round(i[0, 0], 3) == round(1 / 3, 3)
    green = np.array([[[0, 255, 0]]], np.uint8)
    assert round(rgb_to_hsi(green)[0][0, 0]) == 120
    blue = np.array([[[0, 0, 255]]], np.uint8)
    assert round(rgb_to_hsi(blue)[0][0, 0]) == 240
    gray = np.array([[[90, 90, 90]]], np.uint8)
    assert rgb_to_hsi(gray)[1][0, 0] == 0


def test_color_spaces_panels(color_image):
    for sp in ("hsv", "hsi", "lab", "ycrcb"):
        assert len(run("color_spaces", color_image, space=sp).panels) == 3


def test_entropy_known_values():
    assert entropy_bits(np.zeros((10, 10), np.uint8)) == 0.0
    uniform = np.arange(256, dtype=np.uint8).repeat(4).reshape(32, 32)
    assert abs(entropy_bits(uniform) - 8.0) < 1e-9
    two = np.array([[0, 255]] * 8, np.uint8)
    assert abs(entropy_bits(two) - 1.0) < 1e-9


def test_detect_type():
    assert detect_type(np.array([[0, 255], [255, 0]], np.uint8)) == "Binary"
    assert detect_type(np.array([[0, 1], [2, 3]], np.uint8)) == "Grayscale"
    rgb = np.zeros((4, 4, 3), np.uint8)
    rgb[0, 0] = (255, 0, 0)
    assert detect_type(rgb) == "RGB / True Color"
    assert detect_type(np.zeros((4, 4, 3), np.uint8) + 7) == "Grayscale"      # equal channels
    assert detect_type(rgb, "P") == "Indexed"


def test_describe_image_numbers(color_image):
    meta = {"file_size_bytes": 1000, "source_mode": "RGB", "source_bits_per_pixel": 24,
            "source_width": 80, "source_height": 60}
    d = describe_image(color_image, meta, True)["sections"]
    assert d["Dimensions"]["Total pixels"] == "4,800" and d["Dimensions"]["Aspect ratio"].startswith("4:3")
    assert d["Dimensions"]["Megapixels"] == "0.005 MP"
    assert "14.06 KB" in d["Memory"]["Raw memory (working copy, uint8)"]          # 80*60*3 = 14400 B
    assert d["Memory"]["Original file size (compressed)"] == "1000 B"


def test_parameter_validation():
    g = np.zeros((4, 4), np.uint8)
    with pytest.raises(ParamError):
        run("binary", g, method="nope")
    with pytest.raises(ParamError):
        run("binary", g, method="manual", threshold=999)
    with pytest.raises(ParamError):
        run("brightness_contrast", g, alpha="abc")
    with pytest.raises(ParamError):
        run_operation("does_not_exist", {}, g, Context())


def _scene():
    """Dark background with bright discs and a gradient: a realistic image for every algorithm."""
    img = np.tile(np.linspace(20, 90, 120, dtype=np.uint8), (100, 1))
    for cx, cy, r in ((30, 30, 14), (80, 60, 18), (45, 75, 10)):
        cv2.circle(img, (cx, cy), r, 220, -1)
    rgb = np.dstack([img, np.roll(img, 7, axis=1), 255 - img])
    return rgb, img


def test_all_ops_run_on_gray_and_color():
    """Every registered operation must work with its default parameters on gray and colour input."""
    from .helpers import RefCtx
    rgb, gray = _scene()
    for op, spec in OPERATIONS.items():
        for img in (rgb, gray):
            ctx = RefCtx(rgb) if spec.needs_reference else Context()
            r = run_operation(op, {}, img, ctx)[1]
            assert r.image is not None or r.panels or r.message or r.tables or r.metrics, op
            if r.image is not None:
                assert r.image.dtype == np.uint8 and r.image.ndim in (2, 3), op
