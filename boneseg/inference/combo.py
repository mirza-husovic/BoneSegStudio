"""Model 2 engine: fine-tuned SAM 3 finds each bone as its own object, Model 1 places its edge.

Pipeline:

1. The photo is resized to a 2048 px working copy.
2. SAM 3, fine-tuned on bone outlines (AP50 0.456 on the 42 test graves vs 0.354 zero-shot), runs on
   3x3 overlapping tiles + the whole image + a "skull" prompt. Each bone becomes one
   instance mask; masks cut by an inner tile edge and duplicates are dropped.
3. Model 1 runs at full resolution and gives the bone-edge probability ridge.
4. Every instance outline is grown by 1 px, then each point snaps to the nearest Model 1
   ridge within 6 px (points next to another bone stay put so neighbours don't merge),
   smoothed with corners kept, and simplified.
5. Outlines whose mean Model 1 score is below 0.30 are probably stones -> "uncertain".

The outlines themselves are handed to BoneSeg as the centerline vectors (exactly as
drawn, one closed line per bone; re-skeletonizing them would fuse touching bones), and
rendered as thin strokes into a probability-like map (bones 1.0, uncertain 0.45) that
becomes the mask: at the default threshold 0.5 only the bones are drawn, lowering it
to 0.45 or below brings the uncertain outlines in.

SAM 3 is Meta's model under the SAM License (see models/model2/README.md).
"""

from __future__ import annotations

import gc
from types import SimpleNamespace
from typing import Callable

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

from boneseg.config import MODEL2_WEIGHTS_PATH
from boneseg.logging_setup import get_logger

logger = get_logger(__name__)

DELTA_PATH = MODEL2_WEIGHTS_PATH
SAM3_ID = "facebook/sam3"

WORK = 2048            # working resolution (long side) for SAM 3 and the outline geometry
IMG = 1008             # SAM 3 input size
SAM_MIN = 0.2          # lowest SAM 3 threshold the UI offers: candidates down to it are kept,
                       # so changing the threshold needs no second SAM 3 pass
SAM_THR = 0.4          # instance score threshold (gave the test AP50 0.456)
GROW_PX = 1            # SAM 3 masks sit ~0.7 px inside the bone on average
SNAP_R = 6.0           # how far (px) an outline point may move to the Model 1 ridge
SNAP_THR = 0.20        # minimum Model 1 value for a ridge to count
LOCK_R = 3.0           # points this close to another bone don't snap
BONE_SCORE = 0.30      # mean Model 1 along the outline; below -> uncertain (stone?)
SMOOTH = 3.0
CORNER_K, CORNER_DEG = 6, 50
DP = 0.25
BONE_VALUE, UNCERTAIN_VALUE = 1.0, 0.45
STROKE_PX = 3          # full-resolution stroke width of the rendered outlines

_SAM = None            # (model, text embeddings) kept resident: loading costs ~45 s


# --------------------------------------------------------------------------- SAM 3
def _load_sam3(device: torch.device):
    if device.type != "cuda":
        raise RuntimeError("Model 2 needs an NVIDIA GPU (CUDA). Use Model 1 on this computer.")
    if not DELTA_PATH.exists():
        raise FileNotFoundError(f"Model 2 weights not found: {DELTA_PATH}")
    try:
        from transformers import Sam3Model, Sam3Processor
    except ImportError as exc:
        raise RuntimeError("Model 2 needs the transformers package: "
                           "pip install -r requirements-model2.txt") from exc

    def fetch(cls, **kw):
        # Once downloaded, the base weights load from the local cache with no
        # network access at all; only the first run contacts Hugging Face.
        try:
            return cls.from_pretrained(SAM3_ID, local_files_only=True, **kw)
        except OSError:
            logger.info("SAM 3 base weights are not cached yet, downloading from Hugging Face")
            return cls.from_pretrained(SAM3_ID, **kw)

    proc = fetch(Sam3Processor)
    m = fetch(Sam3Model, dtype=torch.float16)
    ck = torch.load(str(DELTA_PATH), map_location="cpu", weights_only=True)
    own = dict(m.named_parameters())
    for name, v in ck["state"].items():
        own[name].data.copy_(v.to(own[name].dtype))
    te = {}
    with torch.no_grad():
        for word in ("bone", "skull"):
            t = proc(text=word, return_tensors="pt")
            te[word] = (m.get_text_features(input_ids=t["input_ids"], attention_mask=t["attention_mask"])
                        .pooler_output.to(device), t["attention_mask"].to(device))
    m.text_encoder = None
    m = m.to(device).eval()
    return m, te


def get_sam3(device: torch.device):
    global _SAM
    if _SAM is None:
        logger.info("Loading SAM 3 (Model 2) from %s …", DELTA_PATH)
        _SAM = _load_sam3(device)
    return _SAM


def unload_sam3() -> None:
    global _SAM
    _SAM = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _forward(m, te, px, device, word):
    tf, tm = te[word]
    B = px.shape[0]
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        return m(pixel_values=px.to(device).to(dtype), text_embeds=SimpleNamespace(pooler_output=tf.expand(B, -1, -1)),
                 attention_mask=tm.expand(B, -1))


def _to_pixels(rgb):
    x = cv2.resize(rgb, (IMG, IMG), interpolation=cv2.INTER_AREA if max(rgb.shape[:2]) > IMG else cv2.INTER_LINEAR)
    return ((x.astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)


def _regions(H, W, n=3, ov=0.25):
    th, tw = int(H / (n - (n - 1) * ov)), int(W / (n - (n - 1) * ov))
    for i in range(n):
        for j in range(n):
            y0 = min(int(i * th * (1 - ov)), H - th)
            x0 = min(int(j * tw * (1 - ov)), W - tw)
            yield "tile", y0, x0, th, tw
    yield "full", 0, 0, H, W


def _raw_predictions(m, te, rgb, device, low, progress_cb=None):
    H, W = rgb.shape[:2]
    out = []
    jobs = [(k, y0, x0, h, w, "bone") for k, y0, x0, h, w in _regions(H, W)] + [("skull", 0, 0, H, W, "skull")]
    with torch.no_grad():
        for n_job, (kind, y0, x0, h, w, word) in enumerate(jobs):
            if progress_cb:
                progress_cb(n_job / len(jobs))
            o = _forward(m, te, torch.from_numpy(_to_pixels(rgb[y0:y0 + h, x0:x0 + w]))[None], device, word)
            sc = (o.pred_logits[0].float().sigmoid() * o.presence_logits[0].float().sigmoid()).cpu().numpy()
            keep = np.nonzero(sc > low)[0]
            if not len(keep):
                continue
            ms = np.concatenate([(F.interpolate(o.pred_masks[0, keep[c:c + 32]].float()[None], size=(h, w),
                                                mode="bilinear", align_corners=False)[0] > 0).cpu().numpy()
                                 for c in range(0, len(keep), 32)])
            for mm, s in zip(ms, sc[keep]):
                if not mm.any():
                    continue
                if kind == "tile" and (mm[0].any() or mm[-1].any() or mm[:, 0].any() or mm[:, -1].any()):
                    if not ((y0 == 0 or not mm[0].any()) and (x0 == 0 or not mm[:, 0].any())
                            and (y0 + h == H or not mm[-1].any()) and (x0 + w == W or not mm[:, -1].any())):
                        continue                    # cut by an inner tile edge: a neighbour tile sees it whole
                ys, xs = np.nonzero(mm)
                out.append(dict(kind=kind, y0=y0 + ys.min(), x0=x0 + xs.min(),
                                m=mm[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy(), s=float(s)))
    return out


def _iou(a, b):
    y0, x0 = max(a["y0"], b["y0"]), max(a["x0"], b["x0"])
    y1 = min(a["y0"] + a["m"].shape[0], b["y0"] + b["m"].shape[0])
    x1 = min(a["x0"] + a["m"].shape[1], b["x0"] + b["m"].shape[1])
    if y1 <= y0 or x1 <= x0:
        return 0.0
    ia = a["m"][y0 - a["y0"]:y1 - a["y0"], x0 - a["x0"]:x1 - a["x0"]]
    ib = b["m"][y0 - b["y0"]:y1 - b["y0"], x0 - b["x0"]:x1 - b["x0"]]
    inter = (ia & ib).sum()
    return inter / max(a["m"].sum() + b["m"].sum() - inter, 1)


def _combine(cands, thr, shape):
    tiles = sorted([c for c in cands if c["kind"] == "tile" and c["s"] > thr], key=lambda c: -c["s"])
    keep = []
    for c in tiles:
        if all(_iou(c, q) < 0.5 for q in keep):
            keep.append(c)
    union = np.zeros(shape, bool)
    for c in keep:
        union[c["y0"]:c["y0"] + c["m"].shape[0], c["x0"]:c["x0"] + c["m"].shape[1]] |= c["m"]
    for c in [c for c in cands if c["kind"] != "tile" and c["s"] > thr]:
        reg = union[c["y0"]:c["y0"] + c["m"].shape[0], c["x0"]:c["x0"] + c["m"].shape[1]]
        if (c["m"] & reg).sum() / max(c["m"].sum(), 1) < 0.3:
            keep.append(c)
            reg |= c["m"]
    pred = np.zeros(shape, np.int32)
    for k, c in enumerate(sorted(keep, key=lambda c: -c["m"].sum()), 1):   # big first, small on top
        sl = (slice(c["y0"], c["y0"] + c["m"].shape[0]), slice(c["x0"], c["x0"] + c["m"].shape[1]))
        pred[sl][c["m"]] = k
    _, inv = np.unique(pred, return_inverse=True)
    return inv.reshape(shape).astype(np.int32)


# --------------------------------------------------------------------------- geometry
def _valid_area(img):
    """The real photo: drops a uniform frame (padding of rectified/georeferenced photos)."""
    H, W = img.shape[:2]
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    vals, cnt = np.unique(border.reshape(-1, 3), axis=0, return_counts=True)
    fill = vals[cnt.argmax()].astype(int)
    inv = (np.abs(img.astype(int) - fill) <= 3).all(axis=2)
    lab, _ = ndi.label(inv)
    edge_ids = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    frame = np.isin(lab, edge_ids[edge_ids > 0])
    if frame.sum() < 0.005 * H * W:
        frame[:] = False
    valid = ~frame
    valid[:2], valid[-2:], valid[:, :2], valid[:, -2:] = False, False, False, False
    return ndi.binary_erosion(valid, np.ones((7, 7)))


def _resample(xy, closed, step=1.0):
    if closed:
        xy = np.vstack([xy, xy[:1]])
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    L = d[-1]
    if L < 2:
        return xy[:-1] if closed else xy
    n = max(int(L / step), 3)
    u = np.linspace(0, L, n + 1)
    r = np.c_[np.interp(u, d, xy[:, 0]), np.interp(u, d, xy[:, 1])]
    return r[:-1] if closed else r


def _gsmooth(xy, closed, sigma):
    if len(xy) < 4 or sigma <= 0:
        return xy
    if closed:
        return ndi.gaussian_filter1d(xy, sigma, axis=0, mode="wrap")
    m = min(int(3 * sigma) + 1, len(xy) - 1)
    ext = np.vstack([2 * xy[0] - xy[1:m + 1][::-1], xy, 2 * xy[-1] - xy[-m - 1:-1][::-1]])
    return ndi.gaussian_filter1d(ext, sigma, axis=0, mode="nearest")[m:m + len(xy)]


def _normals(xy, closed):
    t = np.roll(xy, -1, 0) - np.roll(xy, 1, 0) if closed else np.gradient(xy, axis=0)
    t /= np.maximum(np.hypot(t[:, 0], t[:, 1])[:, None], 1e-9)
    return np.c_[-t[:, 1], t[:, 0]]


def _snap(xy, closed, prob, lock=None):
    """Move each point along its normal to the NEAREST ridge (not the strongest: with two
    close bones the nearest is the bone's own edge); the offsets are then smoothed."""
    n = _normals(_gsmooth(xy, closed, 2.0), closed)
    offs = np.arange(-SNAP_R, SNAP_R + 1e-6, 0.5)
    X = xy[:, 0:1] + offs[None] * n[:, 0:1]
    Y = xy[:, 1:2] + offs[None] * n[:, 1:2]
    s = ndi.map_coordinates(prob, [Y.ravel(), X.ravel()], order=1, mode="nearest").reshape(X.shape)
    c = s[:, 1:-1]
    peak = (c >= s[:, :-2]) & (c >= s[:, 2:]) & (c > SNAP_THR)
    cost = np.where(peak, np.abs(offs[1:-1])[None], np.inf)
    j = cost.argmin(1)
    ok = np.isfinite(cost[np.arange(len(j)), j])
    if lock is not None:
        ok &= ~lock
    d = np.where(ok, offs[1:-1][j], 0.0)
    mode = "wrap" if closed else "nearest"
    d = ndi.median_filter(d, size=9, mode=mode)
    d = ndi.gaussian_filter1d(d, 3.0, mode=mode)
    return xy + d[:, None] * n


def _split_bad(xy, closed, bad, min_len=10):
    """Cut out the parts lying on the image frame -> open pieces."""
    if not bad.any():
        return [(xy, closed)]
    if closed:
        s = int(np.argmax(bad))
        xy, bad = np.roll(xy, -s, 0), np.roll(bad, -s)
    out, cur = [], []
    for p, b in zip(xy, bad):
        if b:
            if len(cur) >= min_len:
                out.append((np.array(cur), False))
            cur = []
        else:
            cur.append(p)
    if len(cur) >= min_len:
        out.append((np.array(cur), False))
    return out


def _corner_idx(xy, closed):
    n = len(xy)
    if n < 2 * CORNER_K + 3:
        return []
    i = np.arange(n)
    if closed:
        a, b = xy[(i - CORNER_K) % n], xy[(i + CORNER_K) % n]
    else:
        a, b = xy[np.clip(i - CORNER_K, 0, n - 1)], xy[np.clip(i + CORNER_K, 0, n - 1)]
    v1, v2 = xy - a, b - xy
    cos = (v1 * v2).sum(1) / np.maximum(np.hypot(*v1.T) * np.hypot(*v2.T), 1e-9)
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    mx = ndi.maximum_filter1d(ang, 2 * CORNER_K + 1, mode="wrap" if closed else "nearest")
    c = np.nonzero((ang > CORNER_DEG) & (ang == mx))[0]
    if not closed:
        c = c[(c > CORNER_K) & (c < n - 1 - CORNER_K)]
    keep = []
    for k in c:
        if not keep or k - keep[-1] > CORNER_K:
            keep.append(k)
    return keep


def _fair(xy, closed):
    """Smooth line that keeps real corners."""
    xy = _resample(xy, closed)
    if len(xy) < 4:
        return xy
    cs = _corner_idx(_gsmooth(xy, closed, 1.5), closed)
    if not cs:
        return _gsmooth(xy, closed, SMOOTH)
    if closed:
        xy = np.roll(xy, -cs[0], 0)
        cs = [c - cs[0] for c in cs] + [len(xy)]
        xy = np.vstack([xy, xy[:1]])
    else:
        cs = [0] + cs + [len(xy) - 1]
    parts = [_gsmooth(xy[a:b + 1], False, SMOOTH)[:-1] for a, b in zip(cs[:-1], cs[1:])]
    parts.append(xy[cs[-1]:cs[-1] + 1])
    out = np.vstack(parts)
    return out[:-1] if closed else out


def _dp(xy, closed):
    return cv2.approxPolyDP(xy.astype(np.float32).reshape(-1, 1, 2), DP, closed).reshape(-1, 2).astype(np.float64)


def _bone_outlines(blab, prob, valid):
    res = []
    H, W = blab.shape
    for k, sl in enumerate(ndi.find_objects(blab), start=1):
        if sl is None:
            continue
        y0, y1 = max(sl[0].start - 12, 0), min(sl[0].stop + 12, H)
        x0, x1 = max(sl[1].start - 12, 0), min(sl[1].stop + 12, W)
        sub = blab[y0:y1, x0:x1]
        r = (sub == k).astype(np.uint8)
        if r.sum() < 30:
            continue
        other = (sub > 0) & (sub != k)
        dist_other = ndi.distance_transform_edt(~other) if other.any() else np.full(r.shape, 1e9)
        cs, _ = cv2.findContours(np.pad(r, 1), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            continue
        c = max(cs, key=len)[:, 0, :].astype(np.float64) - 1 + [x0, y0]
        if len(c) < 12:
            continue
        xy = _gsmooth(_resample(c, True), True, 1.5)
        lx = np.clip(np.round(xy[:, 0] - x0).astype(int), 0, r.shape[1] - 1)
        ly = np.clip(np.round(xy[:, 1] - y0).astype(int), 0, r.shape[0] - 1)
        xy = _snap(xy, True, prob, dist_other[ly, lx] <= LOCK_R)
        xi = np.clip(np.round(xy[:, 0]).astype(int), 0, W - 1)
        yi = np.clip(np.round(xy[:, 1]).astype(int), 0, H - 1)
        res.append(dict(xy=xy, bad=~valid[yi, xi]))
    return res


# --------------------------------------------------------------------------- main
def predict_combo(
    img_rgb: np.ndarray,
    unet: torch.nn.Module,
    device: torch.device,
    predict_unet: Callable[..., np.ndarray],
    progress_cb: Callable[[float], None] | None = None,
) -> tuple[np.ndarray, dict]:
    """Full-resolution RGB uint8 -> (stroke map float32 like a probability map, info).

    ``predict_unet(model, img, progress_cb)`` runs Model 1 at full resolution (no TTA,
    the setting Model 2 was evaluated with)."""
    def sub(a, b):
        return (lambda f: progress_cb(a + (b - a) * f)) if progress_cb else None

    H, W = img_rgb.shape[:2]
    s = WORK / max(H, W)
    w, h = round(W * s), round(H * s)
    rgb = cv2.resize(img_rgb, (w, h), interpolation=cv2.INTER_AREA)
    valid = _valid_area(rgb)

    m, te = get_sam3(device)
    if progress_cb:
        progress_cb(0.02)
    cands = _raw_predictions(m, te, rgb, device, SAM_MIN, sub(0.02, 0.62))

    p7 = predict_unet(unet, img_rgb, sub(0.62, 0.95))
    k = max(1, int(round(H / h)))
    if k > 1:
        p7 = ndi.maximum_filter(p7, size=k)
    p7 = cv2.resize(p7, (w, h), interpolation=cv2.INTER_AREA)
    p7[~valid] = 0

    cache = dict(cands=cands, p7=p7, valid=valid, full=(H, W), work=(h, w))
    out, info = build_combo(cache, SAM_THR)
    if progress_cb:
        progress_cb(1.0)
    return out, info


def build_combo(cache: dict, sam_thr: float) -> tuple[np.ndarray, dict]:
    """SAM 3 candidates (cached) -> objects at ``sam_thr`` -> snapped outlines -> stroke map.

    Cheap compared to SAM 3 itself (a few seconds), so the UI can re-run it when
    the SAM 3 threshold changes."""
    from skimage.segmentation import expand_labels

    H, W = cache["full"]
    h, w = cache["work"]
    p7, valid = cache["p7"], cache["valid"]
    sam_thr = max(float(sam_thr), SAM_MIN)
    lab = _combine(cache["cands"], sam_thr, (h, w))
    lab[~valid] = 0
    lab = expand_labels(lab, GROW_PX)
    obs = _bone_outlines(lab, p7, valid)
    p7d = ndi.maximum_filter(p7, size=7)
    layers = {"bones": [], "uncertain": []}
    for o in obs:
        xi = np.clip(np.round(o["xy"][:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.round(o["xy"][:, 1]).astype(int), 0, h - 1)
        key = "bones" if p7d[yi, xi].mean() >= BONE_SCORE else "uncertain"
        for xy, cl in _split_bad(o["xy"], True, o["bad"]):
            if len(xy) >= 4:
                xy = _dp(_fair(xy, cl), cl)
                if len(xy) >= 3:
                    layers[key].append((xy, cl))

    # render into full resolution: work-pixel centre x -> full coordinate (x + 0.5) * sx -> full pixel index - 0.5
    sx, sy = W / w, H / h
    out = np.zeros((H, W), np.float32)
    lines = []                      # (full-res Nx2 pixel coords, closed, value) -> the vectors BoneSeg shows/exports
    for key, val in (("uncertain", UNCERTAIN_VALUE), ("bones", BONE_VALUE)):
        for xy, cl in layers[key]:
            p = np.c_[(xy[:, 0] + 0.5) * sx - 0.5, (xy[:, 1] + 0.5) * sy - 0.5]
            cv2.polylines(out, [np.round(p * 4).astype(np.int32)], cl, float(val), STROKE_PX, cv2.LINE_8, shift=2)
            lines.append((p, cl, val))
    info = dict(objects=int(lab.max()), bones=len(layers["bones"]), uncertain=len(layers["uncertain"]), lines=lines,
                sam_thr=sam_thr, cache=cache)
    logger.info("Model 2 (SAM 3 threshold %.2f): %d objects -> %d bone outlines, %d uncertain",
                sam_thr, info["objects"], info["bones"], info["uncertain"])
    return out, info
