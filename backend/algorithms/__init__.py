"""Importing this package registers every algorithm with the registry (see registry.py)."""
from . import basic_processing  # noqa: F401  Module 2 + lab extras
from . import histogram  # noqa: F401          Modules 7, 8
from . import quantization  # noqa: F401       Module 3
from . import interpolation  # noqa: F401   Module 4
from . import geometric  # noqa: F401       Module 20, crop/flip
from . import connectivity  # noqa: F401    Module 5
from . import segmentation  # noqa: F401     Module 6
from . import spatial_filters  # noqa: F401  Modules 9, 10, 11
from . import intensity_transforms  # noqa: F401  Module 15
from . import frequency  # noqa: F401  Modules 12, 16
from . import wavelets, walsh_hadamard, dct, pca  # noqa: F401   Modules 13, 17, 18, 19
from . import fingerprint  # noqa: F401  Module 14

from ..registry import MODULE_OF  # noqa: E402

_GROUPS = {
    "Module 2 · Intensity & color": "grayscale binary negative rgb_channels extract_channel colormap indexed_palette local_contrast",
    "Lab extras · brightness & color spaces": "brightness_contrast color_spaces",
    "Module 15 · Intensity transformations": "log_transform gamma_correction piecewise_linear contrast_stretch_points intensity_threshold level_slicing bit_plane_slicing",
    "Module 3 · Quantization & sampling": "sampling quantize_uniform quantize_maxlloyd quantize_kmeans",
    "Module 4 · Interpolation & resizing": "resize interpolation_compare",
    "Module 5 · Distance & connectivity": "distance_metrics distance_transform neighborhood_demo adjacency_check shortest_path connectivity_graph",
    "Module 6 · Segmentation & shape analysis": "threshold connected_components",
    "Lab extras · segmentation & morphology": "region_growing watershed kmeans_segmentation morphology",
    "Module 7 · Histogram analysis & statistics": "histogram_stats",
    "Module 8 · Histogram modification": "hist_stretch hist_shrink hist_slide hist_equalize ahe clahe hist_match",
    "Lab extras · image similarity (ImageMatching2)": "image_similarity",
    "Module 9 · Kernel operations": "kernel_filter kernel_step_demo separable_filter",
    "Module 10 · Smoothing & noise": "add_noise box_filter weighted_filter gaussian_filter order_filter bilateral_filter salt_pepper_removal",
    "Module 11 · Sharpening & edges": "gradient_edges canny_edges laplacian_edges laplacian_sharpen unsharp_mask high_boost",
    "Module 12 · Frequency-domain filtering": "freq_filter",
    "Module 16 · DFT engine": "dft_2d dft_1d",
    "Module 13 · Haar wavelets": "haar_1d haar_2d",
    "Module 14 · Fingerprint": "fingerprint_pipeline",
    "Module 17 · Walsh & Hadamard": "hadamard_walsh_matrix walsh_1d walsh_hadamard_image",
    "Module 18 · DCT & compression": "dct_compress",
    "Module 19 · KLT / PCA": "pca_klt",
    "Module 20 · Geometric transformations": "affine_transform",
    "Geometry basics (lab: crop, flip, rotate)": "crop flip_rotate",
}
for _label, _ids in _GROUPS.items():
    for _id in _ids.split():
        MODULE_OF[_id] = _label
