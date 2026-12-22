"""Two ways a session's work could silently change, both weight-free.

1. Same-name uploads: cameras reuse file names. Opening a second DSCF0001.png
   used to overwrite the first one in uploads/ and inherit its GCP sidecar.
2. Reopening an exported grave: the drawing must come back exactly as it was
   exported (hand edits, Model 2's closed outlines), not re-derived from the
   mask.

Run:
    python tests/test_reopen_and_uploads.py
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from boneseg.data import GeoRef  # noqa: E402
from boneseg.models import MODEL_REGISTRY, unavailable_reason  # noqa: E402
from boneseg.postprocessing import output_to_polylines_px, polylines_px_to_output  # noqa: E402
from boneseg.webui import server  # noqa: E402

H, W = 200, 320


def _png(value: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.full((H, W, 3), value, np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def test_uploads(tmp: Path) -> None:
    server.UPLOADS_DIR = tmp / "uploads"
    client = TestClient(server.create_app())

    def open_(data: bytes) -> dict:
        r = client.post("/api/open", files={"file": ("DSCF0001.png", data, "image/png")})
        r.raise_for_status()
        return r.json()

    first = server.UPLOADS_DIR / "DSCF0001.png"
    open_(_png(60))
    sidecar = first.with_suffix(".png.gcps.json")
    sidecar.write_text("[]", encoding="utf-8")      # stands for the first photo's GCPs

    open_(_png(120))
    assert first.read_bytes() == _png(60), "the first photo was overwritten"
    others = [p for p in server.UPLOADS_DIR.rglob("DSCF0001.png") if p != first]
    assert len(others) == 1 and others[0].read_bytes() == _png(120)
    assert not others[0].with_suffix(".png.gcps.json").exists(), "GCPs leaked to another photo"

    open_(_png(60))
    open_(_png(120))
    assert len(list(server.UPLOADS_DIR.rglob("*.png"))) == 2, "a known photo was stored again"
    assert not list(server.UPLOADS_DIR.glob(".upload_*")), "temporary upload left behind"
    print("[1/4] same-name photos stay apart, the same photo is reused")


def test_reopen(tmp: Path) -> None:
    client = TestClient(server.create_app())
    src = tmp / "grave.png"
    src.write_bytes(_png(60))
    client.post("/api/open", data={"path": str(src)}).raise_for_status()
    client.post("/api/blank_canvas").raise_for_status()
    # Two touching bones: closed outlines that share an edge. Thinning the
    # mask would fuse them, so only the exported lines can bring them back.
    bones = [[[40.0, 60.0], [120.0, 60.0], [120.0, 100.0], [40.0, 100.0], [40.0, 60.0]],
             [[122.0, 60.0], [200.0, 60.0], [200.0, 100.0], [122.0, 100.0], [122.0, 60.0]]]
    client.post("/api/set_vectors", json={"polylines": bones}).raise_for_status()
    before = client.get("/api/vectors").json()["polylines"]
    out = tmp / "out"
    r = client.post("/api/export", json={"choices": ["mask", "geojson"], "out_dir": str(out)})
    r.raise_for_status()
    target = Path(r.json()["target"])

    client.post("/api/open", data={"path": str(src)}).raise_for_status()
    r = client.post("/api/batch_open", json={"path": str(src), "out_dir": str(target)})
    r.raise_for_status()
    assert r.json()["result"]["vectors_locked"] is True
    after = client.get("/api/vectors").json()["polylines"]
    assert len(after) == len(before) == 2, f"{len(before)} outlines became {len(after)}"
    for a, b in zip(before, after):
        assert np.abs(np.array(a) - np.array(b)).max() < 0.01, "an outline moved"
    print("[2/4] a reopened export shows the exported outlines")

    # Lines that no longer match the photo (georeferenced again since the
    # export): fall back to the mask instead of drawing them somewhere else.
    gj = next(target.glob("*_outlines.geojson"))
    d = json.loads(gj.read_text(encoding="utf-8"))
    for f in d["features"]:
        f["geometry"]["coordinates"] = [[x + 5000, y] for x, y, *_ in f["geometry"]["coordinates"]]
    gj.write_text(json.dumps(d), encoding="utf-8")
    client.post("/api/batch_open", json={"path": str(src), "out_dir": str(target)}).raise_for_status()
    moved = np.concatenate([np.array(ln) for ln in client.get("/api/vectors").json()["polylines"]])
    assert moved[:, 0].max() <= W, "outlines placed outside the photo"
    print("[3/4] mismatching outlines are ignored, the mask is used")


def test_round_trip_and_models() -> None:
    from affine import Affine
    lines = [[(10.0, 20.0), (30.5, 40.25)]]
    affine = GeoRef(Affine(0.002, 0.0003, 500000, 0.0003, -0.002, 5000000), None)
    persp = GeoRef(affine.transform, None, homography=np.array(
        [[0.002, 0.0001, 500.0], [0.0001, -0.002, 900.0], [1e-7, 2e-7, 1.0]]))
    for g in (None, affine, persp):
        back = output_to_polylines_px(polylines_px_to_output(lines, g), g)
        assert np.abs(np.array(back[0]) - np.array(lines[0])).max() < 1e-3
    assert unavailable_reason(MODEL_REGISTRY["model2"], torch.device("cpu")) == "needs an NVIDIA GPU"
    print("[4/4] coordinates round-trip; Model 2 says why it cannot run on a CPU")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="boneseg_reopen_", ignore_cleanup_errors=True) as d:
        test_uploads(Path(d))
        test_reopen(Path(d))
    test_round_trip_and_models()
    print("\nReopen + uploads OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
