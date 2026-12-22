"""Central configuration for BoneSeg Studio.

The inference defaults match the training-time evaluation of the model:

    patch 512 / stride 256 (overlap-averaging), threshold 0.5,
    min component 32 px, optional 4-way TTA, AMP on CUDA.

Postprocessing defaults: Zhang-Suen thinning, branch pruning 20 px,
min fragment 40 px, spline smoothing 100 / density 4 / downsample 5.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Trained weights live OUTSIDE the repo (they are large binaries) and are
# downloaded from the releases page. Point the app at them with the
# BONESEG_MODEL_PATH environment variable, or drop the checkpoint at the
# default location below.
def _default_model_path() -> Path:
    """models/model1/ (since v1.2); installs that followed the v1.1 README keep
    the checkpoint in models/final7/, which is still found."""
    env = os.environ.get("BONESEG_MODEL_PATH")
    if env:
        return Path(env)
    new = PROJECT_ROOT / "models" / "model1" / "best_bone_model.pth"
    old = PROJECT_ROOT / "models" / "final7" / "best_bone_model.pth"
    return old if (not new.exists() and old.exists()) else new


DEFAULT_MODEL_PATH: Path = _default_model_path()

# Model 2 = SAM 3 fine-tuned on bone outlines + Model 1. Only the fine-tuned
# parameters are in this file; the SAM 3 base weights come from Hugging Face.
MODEL2_WEIGHTS_PATH: Path = Path(
    os.environ.get(
        "BONESEG_MODEL2_DELTA",
        str(PROJECT_ROOT / "models" / "model2" / "sam3_kosti_best.pt"),
    )
)

# Promptable segmentation (walls, stones, any feature the bone-UNet was
# never trained for) — separate from the bone model, loaded lazily on
# first use so a missing checkpoint doesn't block the rest of the app.
SAM2_CHECKPOINT_PATH: Path = Path(
    os.environ.get(
        "BONESEG_SAM2_PATH",
        str(PROJECT_ROOT / "models" / "sam2" / "sam2.1_hiera_base_plus.pt"),
    )
)
SAM2_CONFIG_NAME: str = "configs/sam2.1/sam2.1_hiera_b+.yaml"

LOGS_DIR: Path = PROJECT_ROOT / "logs"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"

# Staging folder for corrected training pairs saved from the app ("Save to
# training set"). Kept SEPARATE from the training dataset on purpose — the
# user merges staged pairs into the real dataset manually. Layout mirrors
# the dataset: images/ + masks/ + overlays/ + dataset_manifest.csv.
TRAINING_STAGING_DIR: Path = Path.home() / "Desktop" / "UNET_STAGING"

SUPPORTED_EXTENSIONS: tuple[str, ...] = (
    ".jpg", ".jpeg", ".png", ".tif", ".tiff",
)

# The browser editor works at this capped long-side resolution: full-res
# orthophotos (100+ MP) would exhaust browser canvas memory. The Canvas 2D
# editor handles 4096 comfortably (no WebGL texture budget involved), and
# edits are applied back to the FULL-resolution mask as a sparse diff —
# untouched regions keep their original full-res detail. The outlines are the
# middle of the stroke, whatever its width, so the edit-resolution cap
# doesn't degrade the vector deliverable.
MAX_EDIT_DIM: int = 4096


# ---------------------------------------------------------------------------
# Settings dataclasses
# ---------------------------------------------------------------------------
@dataclass
class InferenceSettings:
    """Parameters of the sliding-window forward pass (expensive stage)."""

    patch: int = 512            # window size the model was trained on
    stride: int = 256           # overlap-averaging stride (training-eval value)
    use_tta: bool = False       # 4-way flip TTA (+~0.006 Dice, ~4x slower)
    use_amp: bool = True        # mixed precision on CUDA
    batch_size: int = 8         # tiles per forward pass (eval mode -> identical output)


@dataclass
class PostprocessSettings:
    """Parameters of mask cleanup + skeleton + vectors (cheap stage).

    These can be re-applied to a cached probability map without re-running
    the network, which is what the UI's "Apply settings" button does.
    """

    threshold: float = 0.5          # sigmoid threshold (training-eval value)
    min_component_px: int = 32      # drop mask blobs smaller than this
    erode_px: int = 0               # thin the predicted mask by N px (0 = off)

    # Adaptive (local) thresholding — splits touching bones a global cutoff
    # fuses, at the cost of more background false positives. Off by default;
    # when on, `threshold` above is ignored in favor of the local rule.
    threshold_mode: str = "global"  # "global" | "adaptive"
    adaptive_block: int = 21        # local-neighborhood window (odd px)
    adaptive_offset: float = -0.03  # subtracted from the local mean
    adaptive_floor: float = 0.30    # absolute minimum prob to keep anywhere

    # Split merged strokes: a band wider than split_wide_factor x the
    # typical stroke is cut along its middle into two lines (see
    # postprocessing.cleanup.split_wide_bands). Off by default: it can
    # double a single line where the model was merely unsure.
    split_wide: bool = False

    # Model 2 only: SAM 3 confidence needed for an object to become a bone
    # outline (0.4 = the evaluated setting). Changing it reuses the cached
    # SAM 3 candidates, so it needs no new inference.
    sam_threshold: float = 0.4
    split_wide_factor: float = 1.5

    # Skeletonization
    prune_branch_px: int = 20       # remove terminal skeleton branches shorter than this
    min_skeleton_px: int = 40       # remove isolated skeleton fragments shorter than this
    # "skeletonize" (Zhang-Suen thinning, ~7x faster on a 65 MP grave) or
    # "medial_axis" (the original). Measured 0.2 px apart on real data.
    skeleton_algo: str = "skeletonize"

    # Centerline spline smoothing
    spline_smooth: float = 100.0    # lower bound for splprep's `s`
    spline_density: int = 4         # resampled points per input point
    spline_downsample: int = 5      # keep every Kth skeleton point pre-fit


@dataclass
class DisplaySettings:
    """Purely visual parameters — never affect exported geometry."""

    overlay_opacity: float = 0.55
    overlay_color: tuple[int, int, int] = (0, 200, 220)  # cyan


@dataclass
class ExportSettings:
    """Which artifacts to write and where."""

    output_dir: Path = OUTPUTS_DIR
    save_mask: bool = True
    save_overlay: bool = True
    save_skeleton: bool = True
    save_geojson: bool = True
    save_dxf: bool = True
    save_svg: bool = False
    save_plate: bool = False        # A4 catalog plate PDF (scale bar + north arrow)
    save_geotiff: bool = False      # the PHOTO as GeoTIFF (needs a georeference)

    # Plate title block
    plate_site: str = ""            # site / excavation name printed on plates
    plate_note: str = ""            # free-text note printed under the photo


@dataclass
class AppConfig:
    """Top-level bundle handed to the pipeline and the UI."""

    model_key: str = "model1"   # Model 1 = the production UNet (internally model7, trained on FINAL7, full-frame)
    inference: InferenceSettings = field(default_factory=InferenceSettings)
    postprocess: PostprocessSettings = field(default_factory=PostprocessSettings)
    display: DisplaySettings = field(default_factory=DisplaySettings)
    export: ExportSettings = field(default_factory=ExportSettings)


def ensure_runtime_dirs() -> None:
    """Create logs/ and outputs/ if missing (safe to call repeatedly)."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
