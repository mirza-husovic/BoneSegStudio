# 🦴 BoneSeg Studio

[![CI](https://github.com/mirza-husovic/BoneSegStudio/actions/workflows/ci.yml/badge.svg)](https://github.com/mirza-husovic/BoneSegStudio/actions/workflows/ci.yml)

A local desktop application for **archaeological bone segmentation and
vectorization**: load an orthophoto or grave photo, let a trained model draw
the bone outlines, correct them with full undo/redo, georeference the grave
with its survey points, see all graves of a site together on a map, and export
the drawing to CAD (DXF), GIS (GeoPackage / GeoJSON) or a scaled PDF plan.

Everything runs on your own Windows computer with a single `python app.py`, and
photographs and drawings never leave it. The internet is used in two places
only: the optional **Site view** map loads its map library and the Esri /
OpenStreetMap tiles, and **Model 2** downloads the SAM 3 base weights once.

![A grave photograph and the bone drawing Model 2 made from it](docs/demo.jpg)

*Photograph in, drawing out: raw output of Model 2 at default settings, no
manual correction. The grave comes from a site that is not in the training
dataset.*

---

## Why BoneSeg Studio?

Turning excavation photographs into scaled bone drawings is normally done by
tracing every grave by hand, which is slow and hard to keep consistent across a site.
BoneSeg Studio is designed to shorten that work: a model proposes the bone
outlines, you review and correct them in the interactive editor, and export
straight to DXF / GeoPackage / GeoJSON / SVG / PDF for CAD or QGIS.

---

## The application

![BoneSeg Studio: original photo, bone outlines over the photo, clean drawing](docs/app_demo.gif)

*The same grave in the Original, Skeleton and Clean views.*

![BoneSeg Studio: Skeleton view with the outlines of Model 2](docs/app_ui_skeleton.jpg)

---

## Two models

| | **Model 1** | **Model 2** |
|---|---|---|
| What it is | UNet with an EfficientNet-B3 encoder | SAM 3 fine-tuned on bone outlines, with Model 1 placing the edges |
| What it draws | every bone edge as a line | one closed outline per bone, touching bones kept apart |
| Good at | finding more of the edges | clean outlines that need less joining and deleting |
| Weak at | outlines are open and in many pieces | misses some small bones (ribs, vertebrae, hands, feet) |
| Runs on | GPU or CPU | NVIDIA GPU only |
| Weights | [release asset](https://github.com/mirza-husovic/BoneSegStudio/releases/latest) | **not published**: without them the app runs with Model 1 |

![The same grave drawn by Model 1 (left) and Model 2 (right)](docs/model_comparison.jpg)

*The same test grave, uncorrected: Model 1 left, Model 2 right.*

Measured on the lines the app produces at default settings, for the 42 test
graves of the dataset (not used for training either model), at a working size
of 2048 px on the long side:

| Average per grave | Model 1 | Model 2 |
|---|---|---|
| Line F1, 3 px tolerance | **0.82** | 0.78 |
| Line F1, 5 px tolerance | **0.88** | 0.86 |
| Bones outlined correctly (AP50) | 0.18 | **0.47** |
| Lines in the drawing | 293 | **55** |
| of those closed | 0.5 | **54** |
| Wrong lines (over half their length off the drawing) | 42 | **5.6** |
| Time per grave, RTX 4050 Laptop GPU | **5.5 s** | 14 s |

Line F1 compares the lines with the archaeologist's drawing; only lines within
50 px of that drawing count, so false lines further away (stones, roots) are
not in it. AP50 asks for each bone whether its outline overlaps the drawn one
by at least half. The first Model 2 run after starting the app or switching from
Model 1 takes about 45 s longer, because SAM 3 has to load.

### More examples

![Three more graves from three sites: outlines over the photograph and the drawing](docs/examples.jpg)

*Model 2 at default settings, uncorrected, three graves from three different
sites. The first two sites are not in the training dataset; the third grave
is one of the test graves.*

---

## Highlights

- **One-click inference** on JPG / PNG / TIFF / **GeoTIFF** (drag & drop or browse).
- **Automatic GPU/CPU** selection for Model 1: CUDA is used when available,
  otherwise the CPU. Nothing to configure.
- **Quick settings**: move the sliders and hit *Apply settings* to redraw
  **without re-running the network**. The two thresholds work for both models
  (the SAM 3 threshold only for Model 2); the cleanup and pruning settings are
  for Model 1.
- **One line per bone edge: the bone outline.** Model 1 draws every bone's
  contour as a thin stroke and the middle of that stroke, spline-smoothed, is
  the outline; Model 2 gives every bone its own closed outline. The outline
  is the drawing: what the Skeleton view shows, what you edit, and what every
  export writes.
- **Vector export** to **DXF** (AutoCAD) and **GeoJSON** in the input CRS when
  georeferenced, and to **SVG** in image pixels.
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
  photos keep their CRS in the mask, GeoTIFF, GeoJSON, DXF and site plan.
- Rotating **file logging**, graceful **error handling**, and a modular
  architecture that keeps inference, post-processing and export cleanly
  separated.

---

## Installation

### 1. Prerequisites

- Windows 10/11
- Python 3.11
- (Optional) An NVIDIA GPU with a recent driver. Model 1 works on the CPU too,
  only slower; Model 2 needs the GPU.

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

> Without CUDA the app runs on the CPU, no code change needed.

### 4. Download the model weights

The trained weights are not stored in the repository (53 MB binary). Download
`best_bone_model.pth` from the
[latest release](https://github.com/mirza-husovic/BoneSegStudio/releases/latest)
and put it in `models/model1/` (an older `models/final7/` folder is still found):

```powershell
mkdir models\model1
curl.exe -L -o models\model1\best_bone_model.pth https://github.com/mirza-husovic/BoneSegStudio/releases/latest/download/best_bone_model.pth
```

That is Model 1, the default. See
[License](#license) for the terms the weights are released under.

**Optional: Model 2.** Its fine-tuned weights are not published, so this is only
for people who have the file. Install `pip install -r requirements-model2.txt`,
accept the SAM License on the
[SAM 3 page](https://huggingface.co/facebook/sam3), log in with
`hf auth login`, and put `sam3_kosti_best.pt` in `models/model2/` (or
set `BONESEG_MODEL2_DELTA`). The first run downloads the SAM 3 base weights;
later runs load them from disk. When something is missing, the model list says
what.

**Optional: SAM 2 prompt tool (M).** Click-to-segment for features the bone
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
The server binds to localhost only; your photos and drawings stay on the machine.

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
5. Correct the **outlines directly**: the **Line pen (P)** draws
   outlines in any view (they become vector outlines verbatim —
   never pruned as noise); over the **Skeleton / Clean** views the Eraser
   and Select tools act on the outlines instead of the mask. Direct
   outline edits survive further mask edits and re-applies; they reset
   only when you re-run inference or *Apply settings*.
   The Skeleton/Clean views render the **actual spline-smoothed vector
   polylines** (crisp at any zoom, like GIS/CAD) — exactly the geometry
   the GeoJSON/DXF export writes, so what you see is what you get.
6. **Georeference (G)**: drop the survey point file into the GCP panel,
   click the markers on the photo in any order, check the EPSG (pre-filled
   from the numbers) and **Apply georeference**; the fit error is shown in
   metres. **Check on the map** opens the Site view on this grave.
7. Pick formats under **Export** and click **Export**. Edits you have not
   applied yet are not part of the result, so the app asks you to click
   **Apply edits** first.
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
    the site plan (DXF / GPKG / PDF) with **Bone outlines** on.

### Viewer controls

| Input | Action |
|-------|--------|
| Mouse wheel | Zoom to cursor (any tool, any zoom level) |
| Drag (Pan tool), middle-drag, right-drag, Space+drag | Pan — always available, no zoom required |
| Double-click (Pan tool) / `F` / **Fit** | Fit image to window |
| `B` / `E` / `P` / `S` / `H` | Brush / Eraser / Line pen / Select / Pan |
| `N` / `G` / `M` | Nodes (move line points) / GCP georeferencing / SAM |
| `X` / `J` / `K` | Cut an outline / join two line ends / keep only a rectangle |
| `[` `]` | Tool size down/up |
| `1` `2` `3` `4` `5` | Overlay / Original / Mask / Skeleton / Clean view |
| Ctrl+Z / Ctrl+Y | Undo / redo (mask and outline edits) |
| Delete | Delete the selected component, outline or points |

---

## Project structure

```
BoneSegStudio/
├── app.py                       # launcher (argument parsing + launch)
├── requirements.txt             # pinned dependencies
├── requirements-model2.txt      # extra package for Model 2
├── Dockerfile                   # optional container image (code only)
├── README.md
├── boneseg/                     # the package (headless-usable, no web code except webui/)
│   ├── config.py                # dataclasses: all settings + paths
│   ├── logging_setup.py         # rotating file + console logging
│   ├── pipeline.py              # orchestrates one image / batch end-to-end
│   ├── models/
│   │   └── registry.py          # ModelSpec registry + weight loaders
│   ├── inference/
│   │   ├── device.py            # CUDA detection + CPU fallback
│   │   ├── engine.py            # sliding-window inference + TTA (Model 1)
│   │   ├── combo.py             # Model 2: SAM 3 instances + Model 1 edges
│   │   └── sam.py               # SAM 2 prompt tool
│   ├── data/
│   │   ├── readers.py           # PIL / rasterio image loading (+ GCP sidecars)
│   │   ├── writers.py           # mask, overlay, skeleton, GeoJSON, DXF, SVG, GeoTIFF
│   │   ├── gcp_parse.py         # survey point files (TXT / CSV / Excel)
│   │   ├── crs_guess.py         # EPSG detection from coordinate magnitudes
│   │   ├── georef_fit.py        # GCP affine / homography fit, rectification
│   │   ├── plate.py             # A4 catalogue plate PDF
│   │   └── site.py              # Site view: collect, place, export site plans
│   ├── postprocessing/
│   │   ├── cleanup.py           # threshold + small-object removal
│   │   ├── skeleton.py          # thinning + graph pruning
│   │   └── vectorize.py         # skeleton→smoothed outlines, pixel↔map coordinates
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
    A["Grave photo / orthophoto<br/>JPG · PNG · TIFF · GeoTIFF"] --> B["Model 1<br/>UNet, sliding window"]
    A --> M["Model 2<br/>SAM 3 finds each bone,<br/>Model 1 places its edge"]
    M --> H
    B --> C["Binary mask<br/>threshold + cleanup"]
    EDIT["Manual correction<br/>paint · erase · undo/redo"] -.-> C
    C --> F["Skeleton (thinning)<br/>+ branch pruning"]
    F --> H["Bone outlines<br/>= the drawing"]
    EDIT2["Manual correction<br/>line pen · eraser · nodes"] -.-> H
    C --> J["Export"]
    H --> J
    GCP["GCP georeferencing"] -.-> J
    J --> K["GeoJSON · DXF · SVG · GeoTIFF<br/>mask / overlay / skeleton PNG · plate PDF"]
    K --> L["CAD / GIS tools"]
    K --> S["Site view · site plan<br/>DXF · GeoPackage · PDF"]
```

- **Model 1:** UNet + EfficientNet-B3, 1 output class, 13.16 M parameters,
  trained full-frame on the FINAL7 dataset: 424 annotated grave photographs
  from nine excavation sites, 340 for training, 42 for validation and 42 for
  testing, with photographs of the same grave kept together in one split.
- **Model 2:** SAM 3 (Meta), fine-tuned on bone outlines of the same dataset,
  finds every bone as its own instance (3×3 overlapping tiles + the whole
  image + a "skull" prompt, on a 2048 px working copy). Each outline is grown
  by 1 px, snapped to the Model 1 edge within 6 px, smoothed with corners kept
  and used as it is. Outlines that Model 1 rates as stone are kept back and
  appear when the threshold is lowered to 0.45 or less. SAM 3 step alone:
  AP50 0.456 on the test graves, against 0.354 for SAM 3 without fine-tuning.
- **Weights:** Model 1 is published as a [release asset](https://github.com/mirza-husovic/BoneSegStudio/releases/latest)
  rather than committed to the repository. The active model is set by
  `model_key` in `boneseg/config.py` (default `model1`, shown as Model 1); its checkpoint is
  read from `models/model1/best_bone_model.pth`, and `BONESEG_MODEL_PATH` can
  override the path.
- **Inference (Model 1):** reflect-padded sliding window (patch 512, stride 256),
  sigmoid probabilities averaged over overlaps; optional 4-way flip TTA.
- **Postprocessing (Model 1):** threshold (default 0.5) → remove small components →
  skeleton (Zhang-Suen thinning; medial axis selectable in `config.py`) →
  prune short terminal branches and isolated fragments → spline-smoothed
  bone outlines.
- **Coordinates:** georeferenced inputs produce geo-space rasters, GeoJSON and
  DXF in the input CRS; plain images use pixel coordinates with Y negated to
  match QGIS's placement of an ungeoreferenced raster.
  Photos are georeferenced in the app from survey points (GCP tool); the fit is
  stored next to the photo as `<photo>.gcps.json` plus a world file, so the
  photo reopens georeferenced.
- **Exports:** mask raster, overlay PNG, skeleton PNG, GeoJSON
  (`<stem>_outlines.geojson`), **DXF** (AutoCAD R2010: the drawing on layer
  `BONE_OUTLINE`, closed outlines as closed polylines, the photo on `PHOTO`;
  open in AutoCAD and save as DWG there), SVG, GeoTIFF photo, A4 plate PDF.
  Exports before v1.2 had the drawing on `BONE_CENTERLINE` (and a
  `BONE_OUTLINE` layer with the mask edges, now dropped); the Site view still
  reads them.
- **Site plan (Site view):** the visible graves in one CRS. DXF with layers
  `<grave>_OUTLINES` (the drawing) and `<grave>_PHOTO`; GeoPackage layers
  `bone_outlines`, `photo_footprints` (attribute `grave`) plus one GeoTIFF per photo; an A3 PDF
  at the largest standard scale (1:20 ... 1:10 000) that fits the graves.

To use a different checkpoint of the same architecture, set
`BONESEG_MODEL_PATH`; another model needs an entry in
`boneseg/models/registry.py`, and then appears in the model list.

---

## GPU support

The device is chosen automatically at startup and shown in the header:

- **GPU** — used whenever `torch.cuda.is_available()` succeeds. Mixed precision
  (AMP) is enabled on CUDA for speed.
- **CPU** — automatic fallback for Model 1, several times slower. Model 2 is
  switched off.

If you installed the CPU-only PyTorch wheels, the app runs on CPU with no
changes. If a CUDA build can't reach the driver, the app logs a warning and
degrades to CPU rather than crashing.

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| **"Model weights not found"** | Put `best_bone_model.pth` in `models/model1/` (see Installation, step 4) or set `BONESEG_MODEL_PATH`. |
| **Model 2 is grey in the list** | The list says why: no NVIDIA GPU, weights not installed, or the `transformers` package missing. Model 1 still works. |
| **App opens but inference is slow** | You're on CPU. Install the CUDA PyTorch wheels (see Installation) and confirm the header shows "GPU — …". |
| **CUDA out of memory** | Close other GPU apps; Model 2 needs about 2 GB of free GPU memory. Try Model 1, or a smaller crop of the photo. |
| **rasterio / GDAL install fails** | Install from a prebuilt wheel (`pip install rasterio==1.4.4`); rasterio bundles GDAL on Windows. TIFFs still load via PIL if rasterio is absent — you just lose georeferencing. |
| **"Unsupported file type"** | Only JPG/PNG/TIFF/GeoTIFF are accepted. |
| **Skeleton is empty** | `sknw` may be missing (`pip install sknw`), or the mask is empty at the current threshold — lower the threshold and *Apply settings*. |
| **Port 7860 in use** | The launcher selects the next free port and prints the URL. To force one: `python app.py --port 7861`. |
| **Site view map stays empty** | The map library and basemap tiles come from the internet; check the connection. Single-grave Export works offline. |
| **Double lines in CAD** | A file exported before v1.2 with its mask-edge layer on (`BONE_OUTLINE` next to `BONE_CENTERLINE`, or `<grave>_MASK_EDGE`). Turn that layer off, or export again. |
| **Grave lands far away on the map** | Wrong EPSG for the survey points, or E/N swapped. The Site view says which; fix the EPSG in the GCP panel and apply again. |
| **Logs** | See `logs/boneseg.log` (rotating, 5 MB × 5). Model loading, inference, export and errors are all recorded. |

---

## Future roadmap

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
vectorization of archaeological finds. Both models were trained on a curated
dataset of excavation photo / bone-outline pairs from nine sites.

The weights of Model 1 are published as a release asset so the application can be
run as it is. The archaeological source data behind them (photographs,
drawings, survey coordinates) belongs to the excavating institutions and is
**not** shared here. The example photographs above are cropped, without grave
numbers or coordinates, and none of them was used for training.

---

## Acknowledgements

The models were trained on excavation documentation shared by the institutions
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
get in touch. Model 2 builds on SAM 3, which is under Meta's SAM License. The archaeological source data itself is not part of this
repository and is not licensed here.
