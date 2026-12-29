"""Pinned public data, radiometric conversions and auditable feature extraction."""

import hashlib
import json
from pathlib import Path
import warnings

import h5py
import numpy as np
import pandas as pd
import requests

from . import protocol as p
from .spatial import partition, assert_disjoint


# These are study-area labels inferred from coordinates, not administrative masks.
# The published validation HDF5 has no `region` dataset despite the dataset card.
REGION_BOXES = {
    "Austria": (9, 45, 18, 50),
    "California": (-126, 31, -113, 43),
    "Cuba": (-86, 18, -73, 25),
    "FrenchGuiana": (-55, 1, -50, 7),
    "Ghana": (-4, 4, 2, 12),
    "Greece": (19, 34, 30, 42),
    "Nepal": (80, 26, 89, 31),
    "NewZealand": (165, -48, 180, -33),
    "Paraguay": (-63, -28, -53, -18),
    "ShaanxiProvince": (100, 30, 115, 41),
    "UnitedRepublicofTanzania": (29, -13, 42, 1),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(b)
    return h.hexdigest()


def fetch(destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and sha256(destination) == p.SHA256:
        return destination
    temporary = destination.with_suffix(destination.suffix + ".part")
    with requests.get(p.URL, params={"download": "true", "complete": "1"}, stream=True, timeout=(30, 180)) as r:
        r.raise_for_status()
        with temporary.open("wb") as f:
            for chunk in r.iter_content(8 * 1024**2):
                f.write(chunk)
    if temporary.stat().st_size != p.SIZE or sha256(temporary) != p.SHA256:
        raise ValueError("Source size/checksum mismatch; partial download retained for inspection")
    temporary.replace(destination)
    return destination


def decode_coordinates(decimal, offset):
    decimal, offset = np.asarray(decimal, float), np.asarray(offset, float)
    return np.sign(decimal) * (abs(decimal) + offset)


def study_regions(lat, lon):
    regions = np.full(len(lat), "unknown", dtype=object)
    hits = np.zeros(len(lat), int)
    for name, (west, south, east, north) in REGION_BOXES.items():
        m = (lon >= west) & (lon <= east) & (lat >= south) & (lat <= north)
        regions[m] = name
        hits += m
    if np.any(hits > 1):
        raise ValueError("Overlapping study-area boxes")
    return regions


def reflectance(dn, boa_offset):
    dn = np.asarray(dn)
    offset = np.asarray(boa_offset, dtype=float).reshape((-1,) + (1,) * (dn.ndim - 1))
    sr = np.maximum(0, (dn.astype(float) - 1000 * offset) / 10000)
    return np.where(dn == 0, np.nan, sr)


def radar_db(dn):
    dn = np.asarray(dn, float)
    # 55537 is -9999 represented as uint16; 65535 is also reserved as missing.
    valid = (dn > 0) & (dn != 55537) & (dn != 65535)
    return 20 * np.log10(np.where(valid, dn, np.nan)) - 83


def feature_frame(s2, boa_offset, alos, dem):
    """Summarize a 3x3 centre window, approximately the 25 m GEDI footprint support."""
    s2, alos = reflectance(s2, boa_offset), radar_db(alos)
    dem = np.where(np.asarray(dem) == -9999, np.nan, dem).astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sm, ss = np.nanmean(s2, axis=(1, 2)), np.nanstd(s2, axis=(1, 2))
        am, ast = np.nanmean(alos, axis=(1, 2)), np.nanstd(alos, axis=(1, 2))
        dzdy, dzdx = np.gradient(dem, 10., 10., axis=(1, 2))
        slope = np.nanmean(np.degrees(np.arctan(np.hypot(dzdx, dzdy))), axis=(1, 2))
        elevation = np.nanmean(dem, axis=(1, 2))
    columns = {f"s2_{b}_mean": sm[:, i] for i, b in enumerate(p.BANDS)}
    columns.update({f"s2_{b}_std": ss[:, i] for i, b in enumerate(p.BANDS)})
    band = {b: sm[:, i] for i, b in enumerate(p.BANDS)}
    for name, a, b in [("ndvi", "B08", "B04"), ("ndmi", "B08", "B11"), ("nbr", "B08", "B12"), ("ndre", "B8A", "B05")]:
        denom = band[a] + band[b]
        columns[name] = np.divide(band[a] - band[b], denom, out=np.full(len(sm), np.nan), where=denom > 1e-8)
    columns.update(dict(zip(p.RADAR, [am[:, 0], am[:, 1], ast[:, 0], ast[:, 1], am[:, 0] - am[:, 1]])))
    columns.update(elevation_m=elevation, slope_deg=slope)
    quality = np.mean(np.all(np.isfinite(s2), axis=-1), axis=(1, 2))
    return pd.DataFrame(columns)[p.FEATURES], quality


def prepare(source, output_dir, verify=True):
    source, output = Path(source), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    actual_hash = sha256(source)
    if verify and actual_hash != p.SHA256:
        raise ValueError("Input is not the pinned AGBD-Lite validation file")
    frames = []
    with h5py.File(source, "r") as f:
        if list(f["S2_bands"].attrs["order"]) != p.BANDS or list(f["ALOS_bands"].attrs["order"]) != ["HH", "HV"]:
            raise ValueError("Unexpected band order")
        lat = decode_coordinates(f["GEDI/lat_decimal"][:], f["GEDI/lat_offset"][:])
        lon = decode_coordinates(f["GEDI/lon_decimal"][:], f["GEDI/lon_offset"][:])
        region = study_regions(lat, lon)
        target = f["GEDI/agbd"][:]
        lc = f["LC"][:, 12, 12, 0]
        forest = np.isin(lc, list(range(111, 117)) + list(range(121, 127)))
        meta = pd.DataFrame({"source_row": np.arange(len(lat)), "lat": lat, "lon": lon, "region": region, "agb_mg_ha": target, "forest_class": lc, "s2_date_offset": f["Sentinel_metadata/S2_date"][:]})
        partitions = partition(lat, lon, region)
        meta = pd.concat([meta, partitions], axis=1)
        selected = forest & np.isfinite(target) & (target >= 0) & (region != "unknown") & meta.in_block_core.to_numpy()
        # Read contiguous chunks to avoid slow HDF5 point indexing.
        for start in range(0, len(meta), 1024):
            end = min(start + 1024, len(meta))
            local = selected[start:end]
            if not local.any():
                continue
            feats, quality = feature_frame(f["S2_bands"][start:end, 11:14, 11:14, :], f["Sentinel_metadata/S2_boa_offset"][start:end], f["ALOS_bands"][start:end, 11:14, 11:14, :], f["DEM"][start:end, 11:14, 11:14])
            feats.index = meta.index[start:end]
            good = local & (quality >= .8)
            chunk = pd.concat([meta.iloc[start:end].drop(columns="in_block_core"), feats], axis=1).loc[good]
            chunk["s2_valid_fraction"] = quality[good]
            frames.append(chunk)
        report = {
            "source": p.URL, "revision": p.REVISION, "source_file": p.FILENAME,
            "source_sha256": actual_hash, "source_rows": len(meta),
            "source_forest_rows": int(forest.sum()), "known_region_rows": int((region != "unknown").sum()),
            "forest_valid_target_known_region_core_rows": int(selected.sum()),
            "block_deg": p.BLOCK_DEG, "edge_buffer_m": p.EDGE_BUFFER_M,
            "external_region": p.EXTERNAL_REGION, "seed": p.SEED,
            "region_definition": "nonoverlapping study-area coordinate boxes, not administrative boundaries",
            "region_boxes_wsen": REGION_BOXES,
            "schema_note": "The pinned validation HDF5 lacks the region field listed on its dataset card.",
            "label": "GEDI model-derived AGBD estimates (Mg dry aboveground biomass/ha), not field truth",
            "source_license": "CC-BY-NC-4.0", "feature_names": p.FEATURES,
        }
    df = pd.concat(frames, ignore_index=True)
    assert_disjoint(df)
    path = output / "biomass_features.csv.gz"
    df.to_csv(path, index=False, float_format="%.8g", compression={"method": "gzip", "mtime": 0})
    report.update(retained_rows=len(df), split_counts={k: int(v) for k, v in df.split.value_counts().items()}, region_counts={k: int(v) for k, v in df.region.value_counts().items()}, features_sha256=sha256(path), missing_feature_counts=df[p.FEATURES].isna().sum().astype(int).to_dict())
    (output / "provenance.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"retained_rows": len(df), "split_counts": report["split_counts"], "region_counts": report["region_counts"]}, indent=2), flush=True)
    return path
