"""Model registry.

Every model the application can serve is described by a :class:`ModelSpec`
and registered in :data:`MODEL_REGISTRY`. The UI populates its model
dropdown from the registry and the pipeline never hard-codes an
architecture, so adding another model only requires:

  1. a new ``ModelSpec`` entry (with a new ``family``), and
  2. a builder function registered in ``_BUILDERS`` for that family.

Nothing else in the codebase has to change.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from boneseg.config import DEFAULT_MODEL_PATH, MODEL2_WEIGHTS_PATH
from boneseg.logging_setup import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class ModelSpec:
    """Static description of a registered model."""

    key: str                    # registry id, used in config / UI values
    display_name: str           # human-readable name for the UI
    family: str                 # builder id: "smp-unet" | "combo"
    weights_path: Path
    encoder: str = "efficientnet-b3"
    in_channels: int = 3
    classes: int = 1
    patch: int = 512            # native training patch size
    description: str = ""


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "model1": ModelSpec(
        key="model1",
        display_name="Model 1 — bone edges (UNet, works without a GPU)",
        family="smp-unet",
        weights_path=DEFAULT_MODEL_PATH,
        encoder="efficientnet-b3",
        description=(
            "Production bone-outline model. UNet with an EfficientNet-B3 "
            "encoder. The dataset has 424 annotated grave photographs from nine "
            "excavation sites (340 for training, 42 for validation, 42 for "
            "testing). Draws every bone edge as a line; works without a GPU."
        ),
    ),
    "model2": ModelSpec(
        key="model2",
        display_name="Model 2 — closed outline per bone (SAM 3 + Model 1, needs a GPU)",
        family="combo",
        weights_path=MODEL2_WEIGHTS_PATH,
        description=(
            "Two models together. SAM 3 (Meta), fine-tuned on bone outlines, finds every "
            "bone as its own object, so each bone gets one closed outline and touching "
            "bones stay apart; Model 1 then pins the outline to the exact bone edge. "
            "Misses some small bones (ribs, vertebrae, hands, feet). Needs an NVIDIA "
            "GPU and the SAM 3 base weights from Hugging Face; the first run "
            "takes longer because SAM 3 has to load. Outlines Model 1 rates as "
            "stone appear when the threshold is lowered to 0.45 or less."
        ),
    ),
}


def get_model_spec(key: str) -> ModelSpec:
    """Look up a spec by key, with a helpful error for unknown keys."""
    try:
        return MODEL_REGISTRY[key]
    except KeyError:
        known = ", ".join(sorted(MODEL_REGISTRY))
        raise KeyError(f"Unknown model '{key}'. Registered models: {known}")


# ---------------------------------------------------------------------------
# Builders (one per model family)
# ---------------------------------------------------------------------------
def _build_smp_unet(spec: ModelSpec, device: torch.device) -> torch.nn.Module:
    """smp.Unet with a strict state_dict load."""
    import segmentation_models_pytorch as smp  # deferred: heavy import

    model = smp.Unet(
        encoder_name=spec.encoder,
        encoder_weights=None,       # weights come from the checkpoint
        in_channels=spec.in_channels,
        classes=spec.classes,
    )
    # The checkpoint is a plain state_dict, so weights_only=True is safe and
    # avoids the arbitrary-code-execution risk of the pickle default.
    state = torch.load(str(spec.weights_path), map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model


def _build_combo(spec: ModelSpec, device: torch.device) -> torch.nn.Module:
    """Model 2's own network is Model 1 (edge placement); SAM 3 is loaded
    separately by boneseg.inference.combo and kept resident between images."""
    return _build_smp_unet(MODEL_REGISTRY["model1"], device)


_BUILDERS: dict[str, Callable[[ModelSpec, torch.device], torch.nn.Module]] = {
    "smp-unet": _build_smp_unet,
    "combo": _build_combo,
}


def unavailable_reason(spec: ModelSpec, device: torch.device) -> str | None:
    """Why this model cannot run on this computer, or None when it can.

    Cheap checks only (files, packages, device), so the UI can say it in the
    model list instead of failing after the user presses Run."""
    if spec.family == "combo":
        if device.type != "cuda":
            return "needs an NVIDIA GPU"
        if not spec.weights_path.exists():
            return "weights not installed"
        from importlib.util import find_spec
        if find_spec("transformers") is None:
            return "transformers package not installed"
        spec = MODEL_REGISTRY["model1"]     # Model 2 also needs Model 1
    if not spec.weights_path.exists():
        return "weights not installed"
    return None


def load_model(spec: ModelSpec, device: torch.device) -> torch.nn.Module:
    """Build the architecture, load weights, move to device, set eval mode.

    Raises
    ------
    FileNotFoundError
        If the weights file is missing (surfaced to the UI as a clear message).
    """
    if not spec.weights_path.exists():
        raise FileNotFoundError(
            f"Model weights not found: {spec.weights_path}\n"
            f"See 'Download the model weights' in the README."
        )
    builder = _BUILDERS.get(spec.family)
    if builder is None:
        raise ValueError(f"No builder registered for model family '{spec.family}'")

    logger.info("Loading model '%s' from %s on %s", spec.key, spec.weights_path, device)
    model = builder(spec, device)
    model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("Model '%s' loaded (%.2fM parameters)", spec.key, n_params / 1e6)
    return model
