"""Module 14 - thinning, crossing number and the full pipeline on a synthetic print."""
import cv2
import numpy as np
from scipy import ndimage as ndi

from backend.algorithms.fingerprint import crossing_number, find_minutiae, zhang_suen
from backend.utils.synthetic import synthetic_fingerprint
from .helpers import run

FP, VORTICES = synthetic_fingerprint()


def test_zhang_suen_thins_to_one_pixel_and_keeps_topology():
    bar = np.zeros((30, 60), bool); bar[10:15, 5:55] = True                         # 5-pixel thick bar
    sk = zhang_suen(bar)
    assert sk.sum() > 40 and (sk & ~bar).sum() == 0                                  # inside the shape
    assert ndi.label(sk, structure=np.ones((3, 3)))[1] == 1
    assert (ndi.convolve(sk.astype(int), np.ones((3, 3)), mode="constant") * sk).max() <= 4          # no thick blobs left
    assert sk[:, 25].sum() <= 2                                                      # ~1 pixel thick
    ring = np.zeros((60, 60), np.uint8); cv2.circle(ring, (30, 30), 20, 1, 6)
    sk = zhang_suen(ring.astype(bool))
    assert ndi.label(sk, structure=np.ones((3, 3)))[1] == 1 and ndi.label(~sk)[1] == 2   # still one closed loop (inside + outside)
    two = np.zeros((20, 40), bool); two[3:8, 3:15] = True; two[3:8, 25:37] = True
    assert ndi.label(zhang_suen(two), structure=np.ones((3, 3)))[1] == 2


def test_crossing_number_values():
    line = np.zeros((9, 9), bool); line[4, 1:8] = True
    cn = crossing_number(line)
    assert cn[4, 1] == 1 and cn[4, 7] == 1 and cn[4, 4] == 2                         # ends = 1, middle of a line = 2
    t = line.copy(); t[5:8, 4] = True                                                # T junction
    cn = crossing_number(t)
    assert cn[4, 4] == 3
    m = find_minutiae(t)
    assert sorted(x[2] for x in m) == ["bifurcation", "ending", "ending", "ending"]
    cross = np.zeros((9, 9), bool); cross[4, :] = True; cross[:, 4] = True
    assert crossing_number(cross)[4, 4] == 4                                         # crossing: CN 4 is not reported as a minutia


def test_minutiae_border_and_merge_filters():
    line = np.zeros((20, 40), bool); line[10, 5:35] = True
    roi = np.zeros((20, 40), bool); roi[2:18, 7:33] = True
    assert len(find_minutiae(line)) == 2 and len(find_minutiae(line, roi, margin=3)) == 0
    two = np.zeros((10, 30), bool); two[5, 2:10] = True; two[5, 12:20] = True        # ends at x=9 and x=12 are 3 px apart
    assert len(find_minutiae(two, min_dist=0)) == 4 and len(find_minutiae(two, min_dist=5)) == 3


def test_synthetic_sample_properties():
    assert FP.shape == (320, 320) and FP.dtype == np.uint8
    assert FP[:15, :15].mean() > 150 and FP[160 - 20:160 + 20, 160 - 20:160 + 20].std() > 20      # blank corner, ridged centre
    left, right = FP[130:190, 40:80].mean(), FP[130:190, 240:280].mean()
    assert right > left + 10                                                         # uneven illumination present


def test_pipeline_on_synthetic_print():
    r = run("fingerprint_pipeline", FP)
    assert len(r.panels) == 9 and r.image.shape == (320, 320, 3) and "not a validated biometric" in r.message
    # the synthetic print is built from phase vortices, which produce mainly ridge endings (real prints give both kinds;
    # bifurcation detection itself is verified on constructed skeletons in test_crossing_number_values)
    assert r.metrics["Ridge endings"] >= 8 and r.metrics["Total minutiae"] == len(r.tables[0]["rows"]) >= 8
    found = [(row[2], row[3]) for row in r.tables[0]["rows"]]
    near = sum(any(np.hypot(x - vx, y - vy) < 14 for x, y in found) for vx, vy in VORTICES)
    assert near >= 4                                                                 # most known phase singularities were detected
    skel = r.panels[7]["image"] > 0
    assert 800 < skel.sum() < 12000
    ridge = r.panels[6]["image"] > 0
    assert (skel & ~ridge).sum() == 0                                                # skeleton lies inside the binary ridges
    assert (r.panels[5]["image"][:10, :10] == 0).all() and r.panels[5]["image"][160, 160] == 255     # ROI: background out, finger in


def test_pipeline_variants_and_illumination_suppression():
    outs = {k: run("fingerprint_pipeline", FP, output=k).image for k in ("minutiae", "skeleton", "binary", "enhanced", "original")}
    assert outs["skeleton"].shape == (320, 320) and set(np.unique(outs["binary"])) <= {0, 255}
    for b in ("otsu", "adaptive", "zero"):
        assert run("fingerprint_pipeline", FP, binarize=b).metrics["Skeleton length (px)"] > 500
    assert run("fingerprint_pipeline", 255 - FP, ridges="bright").metrics["Total minutiae"] >= 8
    enh = run("fingerprint_pipeline", FP, output="enhanced", roi=False).image.astype(float)
    illum_before = abs(FP[100:220, 40:100].mean() - FP[100:220, 220:280].mean())
    illum_after = abs(enh[100:220, 40:100].mean() - enh[100:220, 220:280].mean())
    assert illum_after < illum_before / 2                                            # high-pass removed the lighting gradient
    col = cv2.cvtColor(FP, cv2.COLOR_GRAY2RGB)
    assert run("fingerprint_pipeline", col).metrics["Total minutiae"] > 5
    big = cv2.resize(FP, (1000, 1000))
    r = run("fingerprint_pipeline", big, cutoff=8)
    assert "reduced to 800" in r.message and r.image.shape[:2] == (800, 800)
    blank = run("fingerprint_pipeline", np.full((100, 100), 200, np.uint8))
    assert blank.metrics["Total minutiae"] == 0
