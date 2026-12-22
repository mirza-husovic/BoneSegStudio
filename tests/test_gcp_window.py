"""GCP clicks must not depend on which edit window was loaded when clicked.

Zooming in swaps the edit canvas for a full-resolution WINDOW (different
origin and scale). The browser now stores GCP clicks in full-image pixels
and sends ``full: true``; the server must use them as-is, not push them
through the CURRENT window's to_full (that re-mapped earlier clicks to the
wrong spot -> a warped grave after georeferencing).

Run:
    python tests/test_gcp_window.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from boneseg.webui.server import create_app  # noqa: E402

W, H = 5000, 3000
# Ground truth: 1 px = 1 cm, origin at E 500000 / N 5000000, north up.
E0, N0, GSD = 500000.0, 5000000.0, 0.01


def world(px: float, py: float) -> tuple[float, float]:
    return E0 + px * GSD, N0 - py * GSD


def test_gcps_in_full_pixels_ignore_the_edit_window() -> None:
    app = create_app()
    client = TestClient(app)
    state = app.state.studio

    buf = io.BytesIO()
    Image.fromarray(np.full((H, W, 3), 60, np.uint8)).save(buf, "PNG")
    client.post("/api/open", files={"file": ("big.png", buf.getvalue(), "image/png")}
                ).raise_for_status()
    # The user zoomed in: a full-res window far from the image origin.
    client.post("/api/edit_view", json={"x": 3000, "y": 1500, "w": 1500, "h": 1200}
                ).raise_for_status()
    assert state.edit_rect[0] == 3000 and state.edit_scale == 1.0

    clicks = [(200.0, 300.0), (4600.0, 250.0), (2500.0, 2800.0), (400.0, 2700.0)]
    gcps = [{"px": x, "py": y, "e": world(x, y)[0], "n": world(x, y)[1]} for x, y in clicks]
    r = client.post("/api/georef", json={"full": True, "gcps": gcps, "epsg": ""})
    r.raise_for_status()
    t = state.georef.transform
    for x, y in [(0, 0), (W, H), (1234, 2345)]:
        e, n = t * (x, y)
        ex, nx = world(x, y)
        assert abs(e - ex) < 1e-3 and abs(n - nx) < 1e-3, ((x, y), (e, n), (ex, nx))
    assert state.georef.homography is None, "a clean affine must not turn into a warp"


if __name__ == "__main__":
    test_gcps_in_full_pixels_ignore_the_edit_window()
    print("OK")
