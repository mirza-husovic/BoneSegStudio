"""Best-effort EPSG auto-detection from raw GCP coordinate magnitudes.

Field surveys hand this tool raw projected E/N pairs with no CRS metadata
attached (see ``gcp_parse.py``'s docstring) — the numbers alone are the only
signal. Each candidate CRS below carries a plausible raw easting/northing
range (a Gauss-Krüger zone-prefixed easting like 6,402,736 looks nothing
like HTRS96/TM's 519,351 for the same physical point) as a fast pre-filter;
a range match alone isn't proof though — e.g. UTM33N and HTRS96/TM eastings
overlap — so each survivor is also transformed to WGS84 and checked against
a loose Balkan-region bounding box before being accepted.

The E/N columns are also tried swapped, since total-station exports in the
wild disagree on column order (some lead with northing) and the existing
parser has no way to tell without this kind of external check.

This is a *pre-fill*, never a hard override — the caller always leaves the
EPSG field and swap checkbox editable.
"""

from __future__ import annotations

from boneseg.data.readers import HAS_RASTERIO
from boneseg.logging_setup import get_logger

if HAS_RASTERIO:
    import rasterio
    from rasterio.warp import transform as warp_transform

logger = get_logger(__name__)

# Loose WGS84 sanity box a candidate's transformed centroid must land in to
# be considered plausible — wide enough for Croatia/Bosnia/Serbia/Montenegro/
# Slovenia and the Hungarian border strip, tight enough to reject a
# numerically-plausible but geographically-wrong candidate.
_REGION_LON = (12.0, 23.5)
_REGION_LAT = (41.0, 47.0)

# (epsg, name, easting_range, northing_range) — ranges are raw-value
# pre-filters, not exact zone bounds. Listed in rough preference order:
# when two candidates both pass (e.g. 3908 vs. 31276 — same zone-6 numbers,
# different datum realisation, a few hundred metres apart), the earlier one
# wins the "best" slot but both are reported as candidates so the ambiguity
# is visible.
_CANDIDATES: list[tuple[int, str, tuple[float, float], tuple[float, float]]] = [
    (3765, "HTRS96/TM (Hrvatska)", (150_000, 850_000), (4_600_000, 5_250_000)),
    (3908, "MGI 1901 / Balkans zone 6", (6_150_000, 6_850_000), (4_600_000, 5_250_000)),
    (31276, "MGI / Balkan zone 6", (6_150_000, 6_850_000), (4_600_000, 5_250_000)),
    (31275, "MGI / Balkan zone 5", (5_150_000, 5_850_000), (4_600_000, 5_250_000)),
    (23700, "EOV (Mađarska)", (400_000, 950_000), (25_000, 350_000)),
    (32634, "UTM zone 34N (WGS84)", (150_000, 850_000), (4_600_000, 5_250_000)),
    (32633, "UTM zone 33N (WGS84)", (150_000, 850_000), (4_600_000, 5_250_000)),
]


def _median(vals: list[float]) -> float:
    s = sorted(vals)
    return s[len(s) // 2]


def guess_crs(points: list[dict]) -> dict:
    """Guess the EPSG code (+ E/N swap) of raw survey points from magnitude.

    Returns ``{"epsg", "name", "swap", "confidence", "candidates"}`` where
    confidence is "high" (exactly one plausible match), "ambiguous" (more
    than one — e.g. 3908 vs. 31276), or "none". ``candidates`` lists every
    plausible match (each with its own "swap" flag) for the UI to surface.
    """
    empty = {"epsg": None, "name": None, "swap": False,
              "confidence": "none", "candidates": []}
    if not points or not HAS_RASTERIO:
        return empty

    e0 = _median([p["e"] for p in points])
    n0 = _median([p["n"] for p in points])

    passed = []
    for swap, (a, b) in ((False, (e0, n0)), (True, (n0, e0))):
        for epsg, name, (emin, emax), (nmin, nmax) in _CANDIDATES:
            if not (emin <= a <= emax and nmin <= b <= nmax):
                continue
            try:
                lons, lats = warp_transform(
                    rasterio.crs.CRS.from_epsg(epsg),
                    rasterio.crs.CRS.from_epsg(4326), [a], [b])
                lon, lat = lons[0], lats[0]
            except Exception:
                logger.debug("crs_guess: EPSG:%d transform failed", epsg, exc_info=True)
                continue
            if _REGION_LON[0] <= lon <= _REGION_LON[1] and _REGION_LAT[0] <= lat <= _REGION_LAT[1]:
                passed.append({"epsg": epsg, "name": name, "swap": swap,
                                "lon": round(lon, 4), "lat": round(lat, 4)})

    if not passed:
        return empty
    best = passed[0]
    # HTRS96/TM and UTM 33N/34N share the same number ranges over Croatia,
    # so UTM "passes" for every HTRS96 file. Only a second NATIONAL grid
    # (e.g. 3908 vs 31276, a few hundred metres apart) makes the guess
    # genuinely ambiguous; UTM alternatives are reported but don't count.
    national = [c for c in passed if not _is_utm(c["epsg"])]
    confident = len(passed) == 1 or (len(national) == 1 and national[0] is best)
    return {"epsg": best["epsg"], "name": best["name"], "swap": best["swap"],
             "confidence": "high" if confident else "ambiguous",
             "candidates": passed}


def _is_utm(epsg: int) -> bool:
    return 32601 <= epsg <= 32660 or 32701 <= epsg <= 32760


# A GNSS controller left without a projection set often records in a bare
# Transverse Mercator: central meridian 0 deg (Greenwich), scale 1, no false
# easting. In Croatia that gives eastings of ~1.2-1.6 million — outside every
# real national grid, so HTRS96/TM-labelled points land in Romania/Ukraine.
# Found on Rudina 2020 (E 1 366 377, N 5 178 740 = HTRS96 574 803, 5 028 182,
# 13 m from the Rudina 2021 graves surveyed properly in HTRS96).
TM0_PROJ = "+proj=tmerc +lat_0=0 +lon_0=0 +k=1 +x_0=0 +y_0=0 +ellps=GRS80 +units=m +no_defs"
TM0_NAME = "bare Transverse Mercator, central meridian 0° (GNSS default)"


def tm0_to_htrs96(points: list[dict]) -> list[dict] | None:
    """If the raw E/N are bare-TM-0° numbers that land in the region,
    return copies converted to HTRS96/TM (EPSG:3765); else None.

    Only tried when no real CRS candidate matched — the TM-0° numbers do
    not overlap any national grid in the region, so this never overrides
    a correct guess."""
    if not points or not HAS_RASTERIO:
        return None
    e0 = _median([p["e"] for p in points])
    n0 = _median([p["n"] for p in points])
    if not (1_000_000 <= e0 <= 2_000_000 and 4_500_000 <= n0 <= 5_300_000):
        return None
    try:
        lons, lats = warp_transform(TM0_PROJ, "EPSG:4326", [e0], [n0])
    except Exception:
        return None
    if not (_REGION_LON[0] <= lons[0] <= _REGION_LON[1]
            and _REGION_LAT[0] <= lats[0] <= _REGION_LAT[1]):
        return None
    xs, ys = warp_transform(TM0_PROJ, "EPSG:3765", [p["e"] for p in points],
                            [p["n"] for p in points])
    return [{**p, "e": round(x, 4), "n": round(y, 4), "e_raw": p["e"], "n_raw": p["n"]}
            for p, x, y in zip(points, xs, ys)]


def region_check(epsg: int | None, e: float, n: float) -> str | None:
    """Sanity-check a FITTED georeference (called at Apply time, not just at
    load time): reproject the world coordinate to WGS84 and warn when it
    falls outside the Balkan region — this catches a wrong EPSG or a
    mis-applied E/N swap (e.g. the load-time guess already swapped and the
    user toggled the checkbox again, cancelling it out) regardless of how
    the wrong orientation happened, before the user finds out in QGIS.
    """
    if epsg is None or not HAS_RASTERIO:
        return None
    try:
        lons, lats = warp_transform(
            rasterio.crs.CRS.from_epsg(epsg), rasterio.crs.CRS.from_epsg(4326), [e], [n])
        lon, lat = lons[0], lats[0]
    except Exception:
        logger.debug("region_check: EPSG:%s transform failed", epsg, exc_info=True)
        return None
    if _REGION_LON[0] <= lon <= _REGION_LON[1] and _REGION_LAT[0] <= lat <= _REGION_LAT[1]:
        return None
    return (f"Computed location is lon={lon:.2f}, lat={lat:.2f} — far outside "
            "the expected region for this site. Check the EPSG code and the "
            "swap E/N checkbox (a load-time auto-swap may have been "
            "toggled back off).")
