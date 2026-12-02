"""Shared test helpers."""
import numpy as np

from backend.registry import OPERATIONS
from backend.services.processing import Context, run_operation
import backend.algorithms  # noqa: F401

SLIDE_8x8 = np.array([[52, 55, 61, 59, 79, 61, 76, 61], [62, 59, 55, 104, 94, 85, 59, 71], [63, 65, 66, 113, 144, 104, 63, 72],
                      [64, 70, 70, 126, 154, 109, 71, 69], [67, 73, 68, 106, 122, 88, 68, 68], [68, 79, 60, 70, 77, 66, 58, 75],
                      [69, 85, 64, 58, 55, 61, 65, 83], [70, 87, 69, 68, 65, 73, 78, 90]], dtype=np.uint8)


class RefCtx(Context):
    def __init__(self, ref):
        super().__init__(lambda: ref)


def run(op_id, img, /, ref=None, **params):
    ctx = RefCtx(ref) if ref is not None else Context()
    return run_operation(op_id, params, img, ctx)[1]
