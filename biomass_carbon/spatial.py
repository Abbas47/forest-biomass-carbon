"""Deterministic geographic partitions; coordinates are never model inputs."""

import hashlib
import numpy as np
import pandas as pd

from .protocol import BLOCK_DEG, EDGE_BUFFER_M, EXTERNAL_REGION, SEED


def partition(lat, lon, regions, block_deg=BLOCK_DEG, edge_buffer_m=EDGE_BUFFER_M, seed=SEED):
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    if lat.shape != lon.shape or not np.all(np.isfinite(lat + lon)):
        raise ValueError("Finite latitude and longitude arrays of equal shape are required")
    if block_deg <= 0 or edge_buffer_m < 0:
        raise ValueError("Invalid block size or buffer")
    iy, ix = np.floor(lat / block_deg).astype(int), np.floor(lon / block_deg).astype(int)
    # A global grid: region names cannot put the same cell into different subsets.
    blocks = np.array([f"{a}:{b}" for a, b in zip(iy, ix)])
    assignment = {}
    for b in np.unique(blocks):
        u = int.from_bytes(hashlib.sha256(f"{seed}:{b}".encode()).digest()[:8], "big") / 2**64
        assignment[b] = "train" if u < .50 else "tune" if u < .65 else "calibrate" if u < .80 else "test_spatial"
    split = np.array([assignment[b] for b in blocks], dtype=object)
    fy, fx = lat / block_deg - iy, lon / block_deg - ix
    north_distance = np.minimum(fy, 1 - fy) * block_deg * 111_320
    east_distance = np.minimum(fx, 1 - fx) * block_deg * 111_320 * np.cos(np.radians(lat))
    in_core = (north_distance >= edge_buffer_m) & (east_distance >= edge_buffer_m)
    split[np.asarray(regions) == EXTERNAL_REGION] = "test_external"
    # Keep buffer policy identical for external samples to avoid different selection.
    return pd.DataFrame({"block": blocks, "split": split, "in_block_core": in_core})


def assert_disjoint(df):
    if df.source_row.duplicated().any():
        raise ValueError("Duplicate source rows")
    if df.groupby("block").split.nunique().max() != 1:
        raise ValueError("A spatial block crosses subsets")
    if set(df.loc[df.region == EXTERNAL_REGION, "split"]) != {"test_external"}:
        raise ValueError("External-region leakage")
    if set(df.loc[df.split == "test_external", "region"]) != {EXTERNAL_REGION}:
        raise ValueError("Unexpected observations in the external subset")
    required = {"train", "tune", "calibrate", "test_spatial", "test_external"}
    if set(df.split) != required:
        raise ValueError("Missing or unexpected subsets")
