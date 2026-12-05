"""Headless smoke test — exercises the whole pipeline without the web UI.

Loads the real model, runs inference on a small synthetic image, runs
postprocessing (mask cleanup + skeleton + vectors) and exports every
artifact type. Verifies the layers are wired together and the model
checkpoint loads; it does NOT assert prediction quality.

Run:
    python tests/smoke_test.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from boneseg.config import (  # noqa: E402
    AppConfig, DisplaySettings, ExportSettings, InferenceSettings, PostprocessSettings,
)
from boneseg.pipeline import BonePipeline  # noqa: E402


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="boneseg_smoke_"))

    # synthetic 600x800 image with a few bright strokes (bone-like)
    rng = np.random.default_rng(0)
    img = (rng.integers(40, 90, size=(600, 800, 3))).astype(np.uint8)
    img[250:350, 100:700] = 200
    img[100:500, 380:430] = 190
    src = tmp / "synthetic.png"
    Image.fromarray(img).save(src)
    print(f"[1/6] test image written: {src}")

    pipeline = BonePipeline(AppConfig())
    print(f"[2/6] device: {pipeline.engine.device_info.label}")

    # Permissive postprocessing: the synthetic image is not a real grave, so
    # a low threshold gives the model its best chance of predicting something.
    pp = PostprocessSettings(threshold=0.05, min_component_px=0,
                             prune_branch_px=0, min_skeleton_px=0)
    result = pipeline.process(src, InferenceSettings(use_tta=False), pp)
    if result.fg_pixels == 0:
        # A model that (correctly) sees no bones in random noise must not fail
        # the wiring test: hand it a mask through the manual-edit path instead,
        # exactly as the editor's brush does, and carry on.
        print("      model predicted nothing on the noise image — "
              "using a synthetic mask for the export checks")
        synth = np.zeros(img.shape[:2], dtype=np.uint8)
        synth[295:305, 120:680] = 1
        synth[120:480, 400:410] = 1
        result = pipeline.apply_manual_mask(result, synth, pp)
    print(f"[3/6] inference {result.inference_seconds:.1f}s, "
          f"postprocess {result.postprocess_seconds:.1f}s")
    print(f"      mask fg={result.fg_pixels} px, components={result.n_components}, "
          f"centerlines={len(result.polylines_out)}")

    assert result.mask.shape == img.shape[:2], "mask shape mismatch"
    assert result.skeleton.shape == img.shape[:2], "skeleton shape mismatch"
    assert result.prob.dtype == np.float32, "prob should be float32"
    print("[4/6] shape/dtype assertions passed")

    written = pipeline.export(
        result,
        ExportSettings(output_dir=tmp / "out", save_svg=True),
        DisplaySettings(),
        out_dir=tmp / "out",
    )
    for p in written:
        assert Path(p).exists() and Path(p).stat().st_size > 0, f"empty export: {p}"
    assert any(Path(p).suffix == ".dxf" for p in written), "DXF missing from export"
    print(f"[5/6] exported {len(written)} files, all non-empty:")
    for p in written:
        print(f"      {Path(p).name}  ({Path(p).stat().st_size:,} B)")

    # ---- DXF round-trip ----
    import ezdxf  # noqa: E402
    dxf_path = next(p for p in written if Path(p).suffix == ".dxf")
    doc = ezdxf.readfile(str(dxf_path))
    layers = {ly.dxf.name for ly in doc.layers}
    assert {"BONE_OUTLINE", "BONE_CENTERLINE"} <= layers, f"bad DXF layers: {layers}"
    n_ent = len(doc.modelspace())
    assert n_ent > 0, "DXF has no entities"
    print(f"[6/6] DXF round-trip OK: layers {sorted(layers)}, {n_ent} entities")

    print(f"\nSMOKE TEST PASSED. Artifacts in {tmp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
