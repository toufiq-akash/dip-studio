# Audit of the provided project materials

Sources: 12 lab scripts (`lab_originals/*.py`), `DIP-Lab1.pdf` (70 slides), `DIP-Lab2.pdf` (≈30 slides), and the
master project prompt (its Section 3 module list is used as the feature specification, because a separate
`DIP_FEATURES.md` file was **not** in the upload).

## 1. Script-by-script summary

| Script | What it does | Reusable? | Problems found (verified) |
|---|---|---|---|
| `BasicHistEqualization.py` | 8×8 example; histogram, PDF, CDF; `s=(L-1)·CDF` | Math reused as "Basic equalization (slide variant)" | Result is float and never rounded (`s_round` unused) – the slide's 3, 15, 55… are **truncated** `int(s)`, not rounded. `L=256` sits *inside* a for-loop by accident (indentation). `plt.hist(pixels)` on a 2-D array draws one histogram per column. |
| `NormalizedHistEqualization.py` | Standard equalization with `cdf_min`: `round((cdf−cdf_min)/(MN−cdf_min)·(L−1))` | **Yes – correct.** I verified it reproduces the slide table (52→0, 55→12, 58→20, 154→255) | Only cosmetic (`np.round` is half-to-even; slide uses school rounding). |
| `HistogramStretching.py` | Min–max contrast stretching | Yes | Reads a *colour* image but is described as grayscale; uses global min/max over all channels; **division by zero** if `r_max == r_min`; histogram range hard-coded to 0–20 (only suits the low-contrast flower). |
| `ImageContrastHist.py` | Simple / Michelson / RMS contrast | Yes | **uint8 overflow**: `I_max + I_min` is computed in uint8 (250+10 → 4), so Michelson is wrong for bright images (verified: 60.0 instead of 0.923). Statistics are over all colour channels, not luminance. Histogram range hard-coded 0–20. |
| `Image_Contrast.py` | α-contrast (0.5 / 1.8), gray, equalizeHist, CLAHE(clip 20) | Partly | Image is converted BGR→RGB and then `BGR2GRAY` is applied to the RGB array → R and B weights swapped (pure red 200 → 23 instead of 60). `calcHist` range `[0,220]` truncates the histogram. |
| `Image_Contrast-alpha-beta.py` | α/β with `convertScaleAbs` | Idea reused (`brightness_contrast`) | `convertScaleAbs` takes `abs()`, so a negative result is mirrored instead of clipped. Same RGB/BGR gray bug. |
| `Gray-CLAHE.py` | CLAHE(2.0, 8×8) vs equalizeHist | Yes | Same double colour conversion; `calcHist` range `[0,150]`; `equalized` computed but never shown; axes hidden on plots. |
| `Image_Croping-2.py` | Mean/Gaussian/Median/Bilateral, crop, resize, rotate, flip, save | Yes (Phases 6, 9) | Fixed crop box `[100:350,150:450]` (breaks on small images); resize to 300×300 ignores aspect ratio; saves to `D:\…`. |
| `ImageResize.py` | `cv2.resize` to 100×100 | Yes | Slides use `INTER_NEAREST` for "sampling" but the script uses the default (bilinear). |
| `ImageMatching2.py` | **Pixel similarity** between two images (|a−b| ≤ tolerance) | Reused as a separate "Image similarity" tool | **Not histogram matching** despite the name/slide title: no CDF mapping is computed. True histogram specification must be written from scratch. |
| `EdgeDetection.py` | Sobel, Prewitt, Roberts, Canny | Yes (Phase 6) | Filters run on the *colour* image although the slide pipeline says Input → **Grayscale** → edge; Laplacian is in the slide title but missing; hard-coded path. |
| `ImageHistogram.py` | 5×5 toy image histogram | Used as a **regression test** (counts 2,5,3,4,5,2,4) | `minlength=7` hard-coded. |

## 2. Issues in the slides (need your decision)

1. **Quantization slide**: `img*4/256*50` on a uint8 image overflows (200·4 → 32), and `*50` / `*85` are not `255/(L−1)`. The commented formula `q = img·L/256 ; out = q·255/(L−1)` is correct and will be implemented.
2. **HSI example** (100,200,50): slide says S≈0.96, I≈0.505; the slide's *own code formulas* give **S = 0.571, I = 0.458**, H = 100.9°. Hue matches. I implemented the formulas (they are the standard ones).
3. **Bilinear example** (2×2 → 4×4) uses top-left-aligned coordinates (`src = 1 + (dst−1)/2`, replicate at the border). OpenCV uses half-pixel centres and gives different numbers (`[[10,12,17,20],…]`). Module 4/20 will offer **both** conventions.
4. The 2×2 → **3×3** example maps output pixel (3,3) to source (2,2), i.e. scale 2, not 1.5.
5. "Histogram Matching" slide content = pixel similarity (see `ImageMatching2.py`).

## 3. Lab content that is not in the 20-module list (kept, not dropped)

Color spaces (HSV, LAB, YCrCb, HSI) · α/β brightness-contrast · Gaussian noise generation · bilateral filter ·
Sobel/Prewitt/Roberts/Canny · adaptive / Gaussian-adaptive / Otsu thresholding · watershed · region growing ·
K-Means segmentation · crop / flip / 90° rotate · pixel-similarity · morphology (listed in Lab-1 contents) ·
KNN interpolation (Lab-1 slides). Color spaces and α/β are already in the app (Intensity & Color).

## 4. Mapping: existing code → required modules

| Module | Source in your work | Status |
|---|---|---|
| 1 Overview/metadata | `ImageContrastHist.py` (stats), slides (mean/var/std) | **Done (new code)** |
| 2 Intensity & color | `rice` negative slide, Image_Contrast*.py, Lab-1 color slides, indexed-image slide | **Done** |
| 3 Quantization & sampling | `ImageResize.py`, quantization + sampling slides | Phase 4 (Max-Lloyd & K-Means new) |
| 4 Interpolation | resize script, KNN + bilinear slides | Phase 5 (bicubic new) |
| 5 Distance & connectivity | networkx connectivity-graph slide (4-conn only) | Phase 5 (all else new) |
| 6 Segmentation & shape | Lab-2 threshold / watershed / region growing / K-Means | Phase 5 (CCL, area, perimeter… new) |
| 7 Histogram statistics | `ImageHistogram.py`, `ImageContrastHist.py`, mean/var/std slide | Phase 4 (moments, classification new) |
| 8 Histogram modification | Both HistEqualization scripts, `HistogramStretching.py`, CLAHE scripts | Phase 4 (shrink, slide, AHE, matching new) |
| 9 Kernel operations | — | Phase 6 (new) |
| 10 Smoothing | `Image_Croping-2.py` (mean/Gaussian/median/bilateral), noise slides | Phase 6 |
| 11 Sharpening/edges | `EdgeDetection.py` | Phase 6 (Laplacian, unsharp, high-boost new) |
| 12, 16 Frequency / DFT | Lab-1 contents only list DFT/FFT (slides not provided) | Phase 7 (new) |
| 13 Wavelets | — | Phase 8 (new) |
| 14 Fingerprint | — | Phase 9 (new) |
| 15 Intensity transforms | negative slide, α/β scripts | Phase 6 (log, gamma, bit-planes new) |
| 17 Walsh/Hadamard, 18 DCT, 19 PCA | Lab-1 contents mention DCT (slides not provided) | Phase 8 (new) |
| 20 Geometric | crop/resize/rotate/flip script | Phase 9 (affine, shear new) |

## 5. Questions for you (I used the stated default until you answer)

1. Is the "Histogram Matching" lab meant to be **pixel similarity** or **CDF histogram specification**? → I build both.
2. Which **interpolation coordinate convention** should be the default: the slides' top-left aligned one, or OpenCV's half-pixel? → default OpenCV, slide mode selectable.
3. Is there a separate `DIP_FEATURES.md` with extra items beyond the prompt's module list?
4. Your sample images (flower `.bmp`, `rice.tiff`, `car1.jpg`, sunflowers) were not uploaded; I used bundled scikit-image samples. Send them if you want them as built-in samples.
5. Where will it be deployed (Render, PythonAnywhere, college server)? Affects memory limits.


## 6. Additions after the full build
* **Slide error (bilinear 2×2 → 4×4):** by the slide's own coordinates (src = dst/2, replicate beyond the border) the last row must be `30 35 40 40`; the slide prints `30 30 40 40`. The app reproduces the arithmetic, not the typo (test `test_slide_examples`).
* **Slide 3×3 example** corresponds to corners-aligned mapping (src = dst·(in−1)/(out−1)), the 4×4 example to top-left mapping (src = dst/2): they use different conventions. Both are available in Module 4.
* **GaussianBlur(img,(5,5),0)** in the lab uses OpenCV's fixed binomial kernel `[1 4 6 4 1]/16`, not a sampled Gaussian; the app's sigma = 0 reproduces it.
* **High-boost:** A·f − blur equals unsharp masking for A = 2 (not A = 1).
* Lab-1 p. 69 "Right & Left Hand Detection" is a title-only slide (nothing to implement); Lab-1 Sessions 4–6 slides were not provided.
* Michelson contrast in the lab script overflows uint8 (verified numerically); the app computes it in integer/float arithmetic.
