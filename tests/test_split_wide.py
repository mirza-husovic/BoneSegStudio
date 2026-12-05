"""Unit test: merged outline strokes are cut into two lines.

Run:  python tests/test_split_wide.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from scipy import ndimage as ndi

from boneseg.config import PostprocessSettings
from boneseg.postprocessing import (build_skeleton_graph, graph_to_image,
                                    prune_graph, split_wide_bands)


def n_lines_across(mask, x, y0=150, y1=250):
    """Separate centerlines a vertical scan at column x crosses in [y0, y1)."""
    g = prune_graph(build_skeleton_graph(mask), 20, 40)
    col = graph_to_image(g, mask.shape)[y0:y1, x - 2:x + 3].any(axis=1)
    return ndi.label(col)[1]


m = np.zeros((400, 600), np.uint8)
# typical single strokes (7 px) so the image's median width is ~7
for y in (40, 360):
    cv2.line(m, (20, y), (580, y), 1, 7)
cv2.line(m, (20, 60), (20, 340), 1, 7)
cv2.line(m, (580, 60), (580, 340), 1, 7)
# two edges that touch: one 14 px band from x=150 to x=450
cv2.line(m, (150, 200), (450, 200), 1, 14)

assert n_lines_across(m, 300) == 1, "baseline should fuse into one line"
out = split_wide_bands(m)
assert n_lines_across(out, 300) == 2, "wide band should give two lines"
assert n_lines_across(out, 520, 0, 100) == 1  # single strokes untouched
assert (out[40] == m[40]).all() and (out[360] == m[360]).all()
print("wide band -> two lines OK, normal strokes untouched OK")

# a band with a brief narrowing must not rejoin (no ladder rung)
m2 = m.copy()
m2[193:208, 296:304] = 0
cv2.line(m2, (296, 200), (304, 200), 1, 10)   # 10 px neck, still > 0.8 x 7
out2 = split_wide_bands(m2)
assert n_lines_across(out2, 300) == 2, "narrow stretch should be bridged"
print("short narrowing bridged OK")

# empty mask / no wide bands are no-ops
assert split_wide_bands(np.zeros((50, 50), np.uint8)).sum() == 0
plain = np.zeros((100, 100), np.uint8); cv2.line(plain, (10, 50), (90, 50), 1, 7)
assert (split_wide_bands(plain) == plain).all()
assert PostprocessSettings().split_wide is False
print("SPLIT WIDE TEST PASSED")
