# 🦴 BoneSeg Studio

[![CI](https://github.com/mirza-husovic/BoneSegStudio/actions/workflows/ci.yml/badge.svg)](https://github.com/mirza-husovic/BoneSegStudio/actions/workflows/ci.yml)

An offline desktop application for **archaeological bone
segmentation, skeletonization and vectorization**. It wraps a trained
production UNet (EfficientNet-B3) in a fast local web interface: load an
orthophoto or grave photo, run inference, correct the bone lines with full
undo/redo, georeference the grave with its survey points, see all graves of a
site together on a map, and export the drawing to CAD (DXF), GIS (GeoPackage /
GeoJSON) or a scaled PDF plan.

Everything runs locally on Windows with a single `python app.py`; photographs
and drawings never leave the machine. The one exception is the optional
**Site view** map, which loads its map library and the Esri / OpenStreetMap
basemap tiles from the internet. An optional
`Dockerfile` is included for containerized deployment; the model weights stay
outside the image and are mounted at runtime. The app is built for the Windows
desktop: in a container the native file dialogs and *Open folder* do not work,
so type paths instead.

![BoneSeg Studio — excavation photograph to vector bone drawing](docs/demo.png)

*A grave photograph the model had **never seen**, end to end: photograph →
U-Net bone detection → automatic vector line drawing.
Unretouched output at default settings.*

---

## Why BoneSeg Studio?

Turning excavation photographs into scaled bone drawings is normally done by
tracing every grave by hand, which is slow and hard to keep consistent across a site.
BoneSeg Studio is designed to shorten that work: a U-Net proposes the bone
outlines, you review and correct them in the interactive editor, and export
straight to DXF / GeoPackage / GeoJSON / SVG / PDF for CAD or QGIS. One offline desktop app covers
the whole path from photograph to vector drawing.

---

## The application

![BoneSeg Studio interface — original photo, skeleton, and clean vector views](docs/app_demo.gif)

*The interface: load a grave photo, run one-click inference, then flip between
the original photo, the red skeleton over the photo, and the clean vector
line drawing.*

**No manual editing** — every line above is raw model output on a
held-out grave at default settings, captured live from the running app.

<p align="center">
  <img src="docs/app_ui_skeleton.png" width="88%"
       alt="BoneSeg Studio — skeleton view over the excavation photograph">
</p>

---

## Highlights

- **One-click inference** on JPG / PNG / TIFF / **GeoTIFF** (drag & drop or browse).
- **Same inference as the training-time evaluation**: sliding-window
  512 px patches, stride 256 overlap-averaging, threshold 0.5, optional
  4-way TTA, mixed precision on CUDA.
- **Automatic GPU/CPU** selection — CUDA is used when available, otherwise
  the app silently falls back to CPU. Nothing to configure.
- **Live postprocessing**: move the threshold / min-size / pruning sliders and
  hit *Apply settings* to re-render **without re-running the network** (the
  probability map is cached).
- **Skeletonization** with branch pruning and isolated-fragment removal for
  clean archaeological centerlines.
- **One line per bone edge.** The model draws every bone's contour as a thin
  stroke; its spline-smoothed **centerline** is the drawing: what the Skeleton
  view shows, what you edit, and what every export writes. (The stroke's
  outer edge is kept only as an optional check layer, *mask edges*.)
- **Vectorization** to **DXF** (AutoCAD), **GeoJSON** and **SVG**, in the
  input CRS when georeferenced.
- **In-app georeferencing (GCP tool)**: load the survey point file (TXT / CSV /
  Excel) and click the markers in any order; 3 points fit an affine, 4+ also
  correct the perspective of oblique photos. The coordinate system is detected
  from the numbers (HTRS96/TM, HDKS / MGI Balkans zone 6, UTM ...), including
  points a GNSS receiver recorded without a projection set.
- **Site view**: every georeferenced grave of a site on one map (Esri
  satellite or OpenStreetMap), with warnings for graves that are not
  georeferenced, lie far from the rest or outside their coordinate system.
  **Check on the map** shows the grave in the editor right after
  georeferencing. The chosen graves export as one **site plan**: DXF (layer
  per grave, photos as underlay), GeoPackage + GeoTIFF photos for GIS, and an
  A3 **PDF plan at a standard scale**.
- **Batch mode**: point at a folder, get one output subfolder per image plus a
  `batch_summary.json`.
- **Georeferencing preserved** end-to-end: GeoTIFF inputs and GCP-georeferenced
  photos keep their CRS in every raster and vector output.
- Rotating **file logging**, graceful **error handling**, and a modular
  architecture that keeps inference, post-processing and export cleanly
  separated.

---

## Installation

### 1. Prerequisites

- Windows 10/11
- Python 3.11
- (Optional) An NVIDIA GPU with a recent driver for CUDA acceleration. The app
  works on CPU too — it just runs slower.

### 2. Create a virtual environment

```powershell
cd BoneSegStudio
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 3. Install dependencies

PyTorch is installed from the PyTorch index (choose the build that matches
your machine), the rest from PyPI.

**GPU (CUDA 12.1):**
```powershell
pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

**CPU only:**
```powershell
pip install torch==2.5.1 torchvision==0.20.1
pip install -r requirements.txt
```

> The app auto-detects the absence of CUDA and runs on CPU — no code change
> needed.

### 4. Download the model weights

The trained weights are not stored in the repository (53 MB binary). Download
`best_bone_model.pth` from the
[latest release](https://github.com/mirza-husovic/BoneSegStudio/releases/latest)
and put it in `models/final7/`:

```powershell
mkdir models\final7
curl.exe -L -o models\final7\best_bone_model.pth https://github.com/mirza-husovic/BoneSegStudio/releases/latest/download/best_bone_model.pth
```

That is the production model the app loads by default. See
[License](#license) for the terms the weights are released under.

**Optional — SAM 2 prompt tool (M).** Click-to-segment for features the bone
model was not trained on (walls, stones). Install `pip install sam2` and put
`sam2.1_hiera_base_plus.pt` in `models/sam2/` (or set `BONESEG_SAM2_PATH`).
Without it everything else works; the tool just reports that SAM is missing.

---

## Running the application

```powershell
python app.py
```

This opens the app in your browser (**http://127.0.0.1:7860**, or the next
free port if 7860 is taken — the actual URL is printed in the console).
The server binds to localhost only; no data leaves the machine.

Useful flags:

| Flag | Effect |
|------|--------|
| `--port 7861` | Force a specific port (default: auto-pick the first free port from 7860) |
| `--no-browser` | Don't auto-open the browser |
| `--host 0.0.0.0` | Expose on the LAN (off by default) |

### Using it

1. Drop an image anywhere (or **Open image…**), click **Run inference**.
2. Inspect the **Overlay / Original / Mask / Skeleton** view modes; the
   status bar shows the result stats.
3. Adjust sidebar sliders and click **Apply settings** to re-run only the
   fast postprocessing stage. The **overlay opacity** slider updates live.
4. Correct the mask directly on the image: **Brush** adds bone, **Eraser**
   removes it, **Select** picks a whole connected component with one click
   (press **Delete** to remove it), and **Keep (K)** deletes everything
   outside a rectangle you drag around the skeleton (e.g. a neighbouring
   grave). **Ctrl+Z / Ctrl+Y** undo/redo any step.
   **Apply edits** rebuilds the skeleton and vectors from your correction.
5. Correct the **centerlines directly**: the **Line pen (P)** draws
   centerlines in any view (they become vector centerlines verbatim —
   never pruned as noise); over the **Skeleton / Clean** views the Eraser
   and Select tools act on centerlines instead of the mask. Direct
   centerline edits survive further mask edits and re-applies; they reset
   only when you re-run inference or *Apply settings*.
   The Skeleton/Clean views render the **actual spline-smoothed vector
   polylines** (crisp at any zoom, like GIS/CAD) — exactly the geometry
   the GeoJSON/DXF export writes, so what you see is what you get. While
   you are mid-edit the view temporarily shows the raster edit layer;
   after *Apply edits* it returns to crisp vectors.
   When you edit in the Skeleton view, the edited lines also decide the
   outlines: mask parts no line runs through are left out of every export.
6. **Georeference (G)**: drop the survey point file into the GCP panel,
   click the markers on the photo in any order, check the EPSG (pre-filled
   from the numbers) and **Apply georeference**; the fit error is shown in
   metres. **Check on the map** opens the Site view on this grave.
7. Pick formats under **Export** and click **Export**.
8. **Save to training set** — writes `images/<stem>.png`,
   `masks/<stem>.png`, `overlays/<stem>.png` and updates
   `dataset_manifest.csv` in a staging folder
   (default `~/Desktop/UNET_STAGING`), so corrected pairs can later be merged
   into your training dataset by a plain folder copy. The saved mask includes
   all your applied edits.
9. **Batch** (toolbar) — paste an input folder and an output folder, click
   **Process folder**.
10. **Site** (toolbar): add graves (photos, export folders or any exported
    file) with **Graves...** / **Folder...**, tick the ones to show, and export
    the site plan (DXF / GPKG / PDF). Keep **Bone lines** on; **Mask edges** is
    only for checking the raw mask.

### Viewer controls

| Input | Action |
|-------|--------|
| Mouse wheel | Zoom to cursor (any tool, any zoom level) |
| Drag (Pan tool), middle-drag, right-drag, Space+drag | Pan — always available, no zoom required |
| Double-click (Pan tool) / `F` / **Fit** | Fit image to window |
| `B` / `E` / `P` / `S` / `H` | Brush / Eraser / Line pen / Select / Pan |
| `N` / `G` / `M` | Nodes (move line points) / GCP georeferencing / SAM |
| `X` / `J` / `K` | Cut a centerline / join two line ends / keep only a rectangle |
| `[` `]` | Tool size down/up |
| `1` `2` `3` `4` `5` | Overlay / Original / Mask / Skeleton / Clean view |
| Ctrl+Z / Ctrl+Y | Undo / redo mask edits |
| Delete | Delete the selected component |

---

## Project structure

```
BoneSegStudio/
├── app.py                       # launcher (argument parsing + launch)
├── requirements.txt             # pinned dependencies
├── README.md
├── boneseg/                     # the package (headless-usable, no web code except webui/)
│   ├── config.py                # dataclasses: all settings + paths
│   ├── logging_setup.py         # rotating file + console logging
│   ├── pipeline.py              # orchestrates one image / batch end-to-end
│   ├── models/
│   │   └── registry.py          # ModelSpec registry + weight loaders (extensible)
│   ├── inference/
│   │   ├── device.py            # CUDA detection + CPU fallback
│   │   └── engine.py            # sliding-window inference + TTA
│   ├── data/
│   │   ├── readers.py           # PIL / rasterio image loading (+ GCP sidecars)
│   │   ├── writers.py           # mask, overlay, skeleton, GeoJSON, DXF, SVG, GeoTIFF
│   │   ├── gcp_parse.py         # survey point files (TXT / CSV / Excel)
│   │   ├── crs_guess.py         # EPSG detection from coordinate magnitudes
│   │   ├── georef_fit.py        # GCP affine / homography fit, rectification
│   │   ├── plate.py             # A4 catalogue plate PDF
│   │   ├── master.py            # optional cumulative master file
│   │   └── site.py              # Site view: collect, place, export site plans
│   ├── postprocessing/
│   │   ├── cleanup.py           # threshold + small-object removal
│   │   ├── skeleton.py          # thinning + graph pruning
│   │   └── vectorize.py         # skeleton→polylines, mask→smoothed edge rings
│   └── webui/
│       ├── server.py            # FastAPI endpoints + server-side state
│       ├── dialogs.py           # native Windows file / folder dialogs
│       └── static/              # index.html, app.css, app.js + site.js (vanilla JS)
├── tests/
│   ├── smoke_test.py            # headless end-to-end test (needs the weights)
│   └── test_*.py                # weight-free tests, run in CI
├── logs/                        # boneseg.log (rotating) — created at runtime
├── uploads/                     # images opened via the browser — created at runtime
└── outputs/                     # default export location — created at runtime
```

**Layering rule:** only `boneseg/webui` imports FastAPI. The entire processing
pipeline (`inference`, `data`, `postprocessing`, `pipeline`) is usable
headless from scripts and notebooks — see `tests/smoke_test.py`.

The editor is dependency-free JavaScript on a 2D canvas (the Site view map
uses Leaflet, loaded on first use):
pan/zoom always available, stroke-level undo/redo, one-click component
selection, and mask edits applied to the full-resolution mask as a sparse diff.

---

## Model & pipeline

```mermaid
flowchart TD
    A["Grave photo / orthophoto<br/>JPG · PNG · TIFF · GeoTIFF"] --> B["UNet · EfficientNet-B3<br/>sliding-window inference"]
    B --> C["Binary mask<br/>threshold + cleanup"]
    EDIT["Manual correction<br/>paint · erase · undo/redo"] -.-> C
    C --> F["Skeleton (thinning)<br/>+ branch pruning"]
    C --> G["Edge tracing<br/>(smoothed)"]
    F --> H["Centerline polylines<br/>spline-smoothed = the drawing"]
    G --> I["Mask edges<br/>(optional check layer)"]
    C --> J["Export"]
    H --> J
    I --> J
    GCP["GCP georeferencing"] -.-> J
    J --> K["GeoJSON · DXF · SVG · GeoTIFF<br/>mask / overlay / skeleton PNG · plate PDF"]
    K --> L["CAD / GIS tools"]
    K --> S["Site view · site plan<br/>DXF · GeoPackage · PDF"]
```

- **Model:** UNet + EfficientNet-B3, 1 output class, 13.16 M parameters —
  the production model, trained full-frame on the FINAL7 dataset (424 annotated
  grave photographs from nine excavation sites, with photographs of the same
  grave kept together in one split). On held-out graves (scored within 50 px of the annotated
  skeleton): Dice 0.58, and F1 0.81 / 0.86 when a 3 px / 5 px positional
  tolerance is allowed (outlines are ~6 px wide, so
  plain Dice heavily penalizes lines shifted by a pixel or two). The 50 px
  window means false positives far from the skeleton (stones, roots, soil
  texture) are not counted; expect to delete some of those in the editor.
- **Weights:** published as a [release asset](https://github.com/mirza-husovic/BoneSegStudio/releases/latest)
  rather than committed to the repository. The active model is set by
  `model_key` in `boneseg/config.py` (default `model7`); its checkpoint is
  read from `models/final7/best_bone_model.pth`, and `BONESEG_MODEL_PATH` can
  override the path.
- **Inference:** reflect-padded sliding window (patch 512, stride 256),
  sigmoid probabilities averaged over overlaps; optional 4-way flip TTA.
- **Postprocessing:** threshold (default 0.5) → remove small components →
  skeleton (Zhang-Suen thinning; medial axis selectable in `config.py`) →
  prune short terminal branches and isolated fragments → spline-smoothed
  centerline polylines.
- **Coordinates:** georeferenced inputs produce geo-space rasters, GeoJSON and
  DXF in the input CRS; plain images use pixel coordinates with Y negated to
  match QGIS's placement of an ungeoreferenced raster.
  Photos are georeferenced in the app from survey points (GCP tool); the fit is
  stored next to the photo as `<photo>.gcps.json` plus a world file, so the
  photo reopens georeferenced.
- **Exports:** mask raster, overlay PNG, skeleton PNG, GeoJSON (centerlines +
  mask-edge polygons), **DXF** (AutoCAD R2010: the drawing on layer
  `BONE_CENTERLINE`, the photo on `PHOTO`, the `BONE_OUTLINE` mask-edge layer
  switched off; open in AutoCAD and save as DWG there), SVG, GeoTIFF photo,
  A4 plate PDF.
- **Site plan (Site view):** the visible graves in one CRS. DXF with layers
  `<grave>_LINES` (the drawing), optional `<grave>_MASK_EDGE` and
  `<grave>_PHOTO`; GeoPackage layers `bone_lines`, `mask_edges`,
  `photo_footprints` (attribute `grave`) plus one GeoTIFF per photo; an A3 PDF
  at the largest standard scale (1:20 ... 1:10 000) that fits the graves.
- **Site master file** (older and optional; the Site view does this better,
  with photos, checks and a PDF): the *Append to site master file* option merges every
  exported grave into ONE site file set in the output directory:
  `master.gpkg` (GeoPackage — true per-grave layers `<grave>_outlines` /
  `<grave>_centerlines` in QGIS), `master.dxf` (per-grave CAD layers) and
  `master_centerlines/outlines.geojson` (single layer with an `image`
  attribute — GeoJSON has no layer concept). Re-export replaces instead of
  duplicating. Georeferenced graves land at their true world positions;
  plain photos are laid out in a strip. In `master.dxf` the outline layers are
  switched off, as in the per-grave DXF.
- **Viewer:** scroll = zoom, drag = pan, double-click = reset on the
  Overlay / Original / Mask / Skeleton tabs.

To point at a different checkpoint, edit `DEFAULT_MODEL_PATH` in
`boneseg/config.py`, or register a second model in
`boneseg/models/registry.py` (it will appear in the UI model dropdown).

---

## GPU support

The device is chosen automatically at startup and shown in the header and the
Result info panel:

- **GPU** — used whenever `torch.cuda.is_available()` succeeds. Mixed precision
  (AMP) is enabled on CUDA for speed.
- **CPU** — automatic fallback; correct but slower (a 12 MP photo takes a few
  minutes instead of ~20 s).

If you installed the CPU-only PyTorch wheels, the app runs on CPU with no
changes. If a CUDA build can't reach the driver, the app logs a warning and
degrades to CPU rather than crashing.

---

## Example output

![Three-panel figure: excavation photograph, U-Net mask, automatic vector output](docs/demo.png)

*The three stages side by side (still frame): excavation photograph → U-Net
bone detection → automatic vector line drawing.*

![Detected bone outlines drawn over the photograph](docs/example_overlay.png)

The detected bone outlines (red) drawn back over the input photograph — skull,
ribs, vertebrae and long bones are each segmented, then written to GeoJSON /
DXF / SVG. Both figures are raw model output at default settings (threshold
0.5, min object 32 px) — no manual cleanup.

![A second grave — the same pipeline on a different burial](docs/example_gr79.png)

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| **"Model weights not found"** | Check `DEFAULT_MODEL_PATH` in `boneseg/config.py` points at `best_bone_model.pth`. |
| **App opens but inference is slow** | You're on CPU. Install the CUDA PyTorch wheels (see Installation) and confirm the header shows "GPU — …". |
| **CUDA out of memory** | Close other GPU apps; the model itself is small (13 M params) but very large orthophotos allocate big overlap buffers. Split the image or run on CPU. |
| **rasterio / GDAL install fails** | Install from a prebuilt wheel (`pip install rasterio==1.4.4`); rasterio bundles GDAL on Windows. TIFFs still load via PIL if rasterio is absent — you just lose georeferencing. |
| **"Unsupported file type"** | Only JPG/PNG/TIFF/GeoTIFF are accepted. |
| **Skeleton is empty** | `sknw` may be missing (`pip install sknw`), or the mask is empty at the current threshold — lower the threshold and *Apply settings*. |
| **Port 7860 in use** | The launcher now auto-selects the next free port and prints the URL. To force one: `python app.py --port 7861`. |
| **Site view map stays empty** | The map library and basemap tiles come from the internet; check the connection. Single-grave Export works offline. |
| **Double lines in CAD** | A mask-edge layer is on (`BONE_OUTLINE` / `<grave>_MASK_EDGE`). Turn it off; the drawing is `BONE_CENTERLINE` / `<grave>_LINES`. |
| **Grave lands far away on the map** | Wrong EPSG for the survey points, or E/N swapped. The Site view says which; fix the EPSG in the GCP panel and apply again. |
| **Logs** | See `logs/boneseg.log` (rotating, 5 MB × 5). Model loading, inference, export and errors are all recorded. |

---

## Future roadmap

The architecture was designed so this slots in with minimal refactoring:

- **Alternative / additional models** — add a `ModelSpec` + builder in
  `boneseg/models/registry.py` and the UI dropdown updates automatically. New
  model families register their own builder without touching the rest of the
  pipeline, which stays model-agnostic.
- **Configurable catalogue plates** — the current A4 plate is a fixed
  drawing-only layout (scale bar, north arrow, title block) and batch mode
  already stacks them into one `catalog.pdf`. Configurable templates —
  photo-and-drawing side by side, custom title-block fields, alternate paper
  sizes — build on the existing `render_plate_figure` / `PipelineResult`.
- **Site plan options**: choose the scale and paper size of the PDF plan
  (now automatic, A3).

---

## About

Research tool developed as part of a personal project on automatic
vectorization of archaeological finds. It is built around a U-Net
(EfficientNet-B3 encoder) trained on a curated dataset of excavation photo /
bone-outline pairs from 9 sites.

The trained weights are published as a release asset so the application can be
run as it is. The archaeological source data behind them (photographs,
drawings, survey coordinates) belongs to the excavating institutions and is
**not** shared here. The demo images above use a photograph the model was never
trained on.

---

## Acknowledgements

The model was trained on excavation documentation shared by the institutions
and archaeologists who produced it. That data is not distributed with this
repository and remains theirs.

Thanks to the **Croatian Conservation Institute** for the excavation
photographs and drawings that make up most of the training set, to
**Geoarheo d.o.o.** for documentation from their own projects, and to
**Dr. Mirko De Tomassi** for sharing material from his fieldwork.

---

## License

The **code** is released under the [MIT License](LICENSE) — free to use, modify
and distribute with attribution.

The **trained weights** distributed with the releases are made available for
research and other non-commercial use, with attribution to this repository.
They were trained on excavation data provided by partner institutions, which is
why they carry a narrower permission than the code. For commercial use, please
get in touch. The archaeological source data itself is not part of this
repository and is not licensed here.
