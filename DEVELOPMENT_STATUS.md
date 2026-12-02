# DEVELOPMENT STATUS

**All 20 modules are implemented and tested.** 74 operations · 144 automated tests · every operation exercised through the
real HTTP API on 5 images and through the real front-end code. What is *not* verified is listed in §5 — please read it.

| Check | Result |
|---|---|
| `pytest backend/tests` | **144 passed** |
| Every operation × 5 sample images through the live server (defaults) | **370 runs, 0 failures, none slower than 3 s** |
| Every tool of every section driven through the real UI code (jsdom: select tab → set up → Preview/Run) | **74 / 74 tools, 0 errors, 0 JavaScript errors** |
| Real browsers / real phones / visual layout at 360–430 px | **not tested** (no browser was available to me) |
| Deployment to a hosting service | **not tested** (instructions only) |

## 1. Requirement → implementation → verification

Test files are in `backend/tests/`. "Ref" = compared with a trusted implementation (OpenCV, SciPy, NumPy) or a hand/slide value.

### Module 1 — Image overview & metadata dashboard (`/api/info`, `algorithms/image_info.py`)
Type (binary/gray/RGB/indexed-from-file), width/height, pixels, megapixels, aspect ratio, bit depth, original file size vs raw memory
(kept separate), entropy (gray + R/G/B), intensity stats, histograms. Tests: `test_basic_processing`, `test_api` (hand-computed values, entropy 0/1/8 bits).

### Module 2 — Intensity & colour (`basic_processing.py`)
grayscale (3 methods; Ref cv2) · binary (manual/Otsu/mean; Ref cv2) · negative (slide matrix) · RGB channels (6 previews) · extract channel ·
colormap · indexed palette (median-cut / K-Means, table) · local contrast map · lab extras: α/β, HSV/HSI/LAB/YCrCb (HSI vs pure R/G/B).

### Module 3 — Quantization & sampling (`quantization.py`, `test_histogram_quantization`)
sampling (grid = img[::n,::n], area, bilinear, enlarge-back) · uniform 3-bit / 2-bit / 1-bit / custom L (exact level sets {0,85,170,255}, {0,36,73,…,255}) ·
Max-Lloyd (thresholds = midpoints; MSE < uniform on a skewed histogram) · K-Means (≤K colours, deterministic). Level tables + mapping plots shown.

### Module 4 — Interpolation & resizing (`interpolation.py`, `test_interpolation_geometric`)
Own nearest / bilinear / bicubic (Keys a = −0.75). **Ref cv2.resize:** nearest identical, bilinear ±1, bicubic ±3 (mean < 0.3). Scale factors or exact size,
three coordinate conventions (OpenCV, slide top-left, corners-aligned; both slide examples reproduced), comparison tool with difference maps and a worked bilinear example.

### Module 5 — Distance & connectivity (`connectivity.py`, `test_connectivity_segmentation`)
Euclidean / city-block / chessboard (+ distance "balls", distance transform; Ref SciPy) · N4, ND, N8 (border cases) · 4-, 8-, m-adjacency (m-rule tested) ·
BFS shortest path (4/8/m; equals D4/D8 on a full mask; walls; diagonals) · pixel connectivity graph (nodes/edges/components). Coordinates by typing or "Use picked pixel".

### Module 6 — Segmentation & shape analysis (`segmentation.py`)
global / Otsu / mean / adaptive-mean / adaptive-Gaussian thresholding · **own two-pass connected-component labelling with union-find (same partition as SciPy for 4- and 8-connectivity)** ·
object count, area, perimeter, centroid, bounding box, circularity (exact on a rectangle: area 200, perimeter 56, centroid (14.5,14.5)); coins image: ≥15 objects, equals OpenCV.
Lab extras: region growing (equals the lab's stack algorithm), watershed, K-Means segmentation, morphology.

### Module 7 — Histogram analysis (`histogram.py`)
256-bin + RGB histograms · mean, variance, std, 3rd central moment, skewness (Ref NumPy/SciPy) · Dark/Light/Low/High contrast and Unimodal/Bimodal/Multimodal with the measured numbers and rules printed ·
simple/Michelson (**uint8 overflow of the lab script fixed**)/RMS contrast.

### Module 8 — Histogram modification (`histogram.py`)
stretching (global / per-channel / luminance, percentile clip, α, β) · shrinking · sliding · global equalization — **both lab formulas reproduce the slide tables** (52→0, 55→12, 58→20, 154→255; basic 3, 15, 55) ·
AHE (own, tile LUTs + bilinear blending; 1 tile = global HE) · CLAHE (OpenCV as in the lab, and own clipped implementation within 15 grey levels of OpenCV) ·
histogram matching/specification with a second image (CDF gap shrinks > 5×; self-match = identity) · lab's pixel-similarity tool. Before/after histograms for every operation.

### Module 9 — Kernel operations (`spatial_filters.py`, `test_spatial_intensity`)
correlation and convolution (180° rotation) with zero / replicate / mirror padding — **Ref cv2.filter2D (3 borders) and scipy.ndimage.convolve, error < 1e-9** ·
custom kernel input with validation · step-by-step single-pixel demo (checked against the full filter) · separable vs non-separable (SVD rank test, timings, max difference < 1e-9).

### Module 10 — Smoothing & noise reduction
box (any odd N), weighted, Gaussian (sigma = 0 reproduces OpenCV's fixed kernels used in the lab), median / min / max / midpoint (**equal to cv2.medianBlur / erode / dilate**), bilateral,
Gaussian / salt-and-pepper / uniform noise generator (seeded), salt-and-pepper removal comparison (median beats mean by > 3 dB PSNR).

### Module 11 — Sharpening & edges
Sobel / Prewitt / Roberts / Scharr (Gx, Gy, magnitude, direction; **Sobel equals cv2.Sobel**; runs on grayscale as the slide pipeline says) · Canny (equals cv2.Canny) · Laplacian (+/− on both sides of an edge) ·
Laplacian sharpening · unsharp masking · high-boost (A = 2 ⇔ unsharp k = 1, A = 1 = high-pass).

### Module 12 — Frequency-domain filtering (`frequency.py`, `test_frequency`)
Centred spectrum, log spectrum, ideal / Butterworth / Gaussian low-pass and high-pass, band-reject and band-pass (all three shapes), cutoff + order + band width, optional zero-padding.
Verified: LP + HP = 1, band-reject + band-pass = 1, H = 0.5 at D = D₀ for Butterworth, identity filter reconstructs to 1e-9, a 4-cycle sine kept / a 40-cycle sine removed by the right filters. Shows image, spectrum, mask, filtered spectrum, profile, output.

### Module 13 — Wavelets (`wavelets.py`)
Own orthonormal Haar, 1-D and 2-D, levels 1–4, LL / LH / HL / HH for every level, pyramid, exact / approximation-only / thresholded reconstruction. Verified: hand values, exact reconstruction (< 1e-9) for odd and even sizes, Parseval, edge orientation (horizontal edge → LH only, vertical → HL only).

### Module 14 — Fingerprint (`fingerprint.py`, `test_fingerprint`)
Gaussian high-pass in the frequency domain (configurable D₀; the lighting gradient of the test print drops by > 2×) → ROI → binarisation (Otsu / adaptive / zero) → clean-up → **Zhang–Suen thinning (own; thickness ≈ 1 px, topology kept: bar, ring, two blobs)** →
crossing-number minutiae (CN = 1 ending, 3 bifurcation; T-junction and crossing unit-tested) with border and merge filters. All 9 stages shown. Always labelled "demonstration, not a validated biometric system".

### Module 15 — Intensity transformations (`intensity_transforms.py`)
negative (Module 2) · log · gamma with **live slider preview** · piecewise-linear (validated control points) · two-point contrast stretching · thresholding transform (binary / to-zero / truncate) ·
level slicing with background retain / suppress · bit-plane slicing (all eight planes shown, choose planes to keep; planes sum back to the image). Transfer curve and histograms shown.

### Module 16 — DFT engine (`frequency.py`)
1-D DFT/IDFT and 2-D DFT/IDFT **from the definition** (matrix form) vs NumPy FFT (< 1e-9) · magnitude, log magnitude, phase, DC cross, DC-only, magnitude-only and phase-only reconstructions ·
numerical checks displayed: reconstruction error, Parseval, DC = Σf = M·N·mean, sine peaks at k = 3 and 10 exactly.

### Module 17 — Walsh & Hadamard (`walsh_hadamard.py`)
Recursive Hadamard H2…H64, Walsh (sequency-sorted), sequency + CAL/SAL classification (even → symmetric, odd → antisymmetric; verified), H·Hᵀ = N·I ·
forward/inverse on any vector · **fast Walsh–Hadamard (additions/subtractions) equals the matrix product**, FWHT∘FWHT = N·I · 2-D block transform with % of coefficients kept (exact at 100 %, fast = matrix when truncating).

### Module 18 — DCT & compression (`dct.py`)
Own orthonormal DCT matrix (**Ref scipy.fft.dctn and cv2.dct**), 4/8/16/32 blocks, JPEG quantisation tables (quality 50 = standard table, 100 = all ones), zig-zag, energy-compaction curve (≤ 6 of 64 coefficients hold 90 % on a photo), basis functions, quantisation matrix,
reconstruction + error image + PSNR + entropy estimate. Lossless mode is exact. The compression ratio is an **estimate** (no entropy coder/file produced).

### Module 19 — KLT / PCA (`pca.py`)
Patches or RGB pixels → mean, explicit covariance (**Ref np.cov**), eigenvalues/eigenvectors (**Ref eigvalsh; C·V = V·Λ**), projection, reduction, reconstruction (k = d is exact), explained variance, eigen-patches, covariance heat-map, decorrelation check (off-diagonal < 1e-8).

### Module 20 — Geometric transformations (`geometric.py`)
Scale, rotation, translation, shear, 3×3 affine matrix + inverse + corner mapping table + transformed grid, nearest / bilinear / bicubic by inverse mapping, "same size" or "expand" canvas.
**Ref:** 90° rotation = `np.rot90`; rotation within 1 grey level of `cv2.warpAffine`; integer coordinates reproduce the image exactly. Lab crop / flip / rotate-90 with adjustable numbers.

## 2. Platform features (all verified through the API tests and the UI sweep)
Upload (browse, drag-and-drop, samples incl. a synthetic fingerprint) · one upload, unlimited sequential operations · Preview vs Apply · Undo / Redo / Reset / jump to any step (+ Ctrl+Z / Ctrl+Y) ·
original never modified · side-by-side, before/after slider, original, processed · zoom, pixel inspector, "use picked pixel" for coordinate tools · live-preview sliders · reference image upload (with thumbnail) ·
PNG/JPG/BMP/TIFF/WEBP download (PNG lossless round-trip tested) · searchable algorithm reference (Help) · per-tool "Algorithm information" (what / formula / inputs / outputs) ·
safe uploads (type, size, pixel limits, corrupt/empty/script files rejected) · session isolation · history limit 30 + original.

## 3. Lab materials
All 12 scripts and both PDFs were read; every script maps to a feature (docs/AUDIT.md §1, §4). Fixed in the *new* code (originals untouched in `lab_originals/`):
uint8 overflow (Michelson, quantization), BGR/RGB double conversion, truncated histogram ranges, `convertScaleAbs` abs-wrap, division by zero in stretching, hard-coded paths/crop,
edge filters on colour instead of grayscale, "histogram matching" that was really pixel similarity.

## 4. Not implemented (honest list)
* **KNN interpolation** (a Lab-1 slide): covered by nearest / bilinear / bicubic only.
* **HSI → RGB inverse conversion** (Lab-1 slides): only RGB → HSI.
* **YCbCr / Lab "by hand via XYZ"** slide derivations: the app uses OpenCV's conversions.
* Lab-1 contents list Sessions 4–6 (feature extraction Harris/HOG/LBP/GLCM/SIFT/ORB, object detection, OCR): not in your 20-module specification, slides not provided, **not implemented**. Morphology is included.

## 5. Known limitations / not verified
1. **Never viewed in a real browser or on a phone.** Layout is mobile-first CSS (breakpoints 640 / 900 / 1000 / 1300 px, 44 px touch targets, off-canvas menu) but unchecked visually. Please test at 360 / 390 / 430 px and report problems.
2. **Fingerprint pipeline was tested only on a synthetic print** (no real fingerprint data available). The synthetic print produces mainly ridge *endings*; bifurcation detection is verified on constructed skeletons. Real prints will need parameter tuning (cutoff, clean-up size).
3. Images larger than 2000 px (long side) are down-scaled on upload; fingerprint thinning reduces to ≤ 800 px; definition-based DFT works on ≤ 128 px; path search ≤ 300 k pixels; own two-pass labelling ≤ 500 k pixels (OpenCV is used above that, and the tool says so).
4. Educational texts are written for an undergraduate level but have not been reviewed against your instructor's wording.
5. Slide inconsistencies (HSI example numbers, bilinear last row, 3×3 example scale) — see AUDIT.md §2.
6. Sessions are files on one server; run a single gunicorn worker. Deployment instructions are in README.md but untested.
7. The estimated DCT compression ratio and the OpenCV-based colour-space conversions are indicative / library-provided.

## 6. Test results
`python -m pytest backend/tests -q` → **144 passed** (final run before packaging). Test files:
`test_basic_processing`, `test_api`, `test_histogram_quantization`, `test_interpolation_geometric`, `test_connectivity_segmentation`, `test_spatial_intensity`, `test_frequency`, `test_transforms`, `test_fingerprint`.
