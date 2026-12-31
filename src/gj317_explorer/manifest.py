"""Select local ESO products against a checked archive manifest."""

from __future__ import annotations

import csv
from pathlib import Path


def read_gj317_harps_ids(path: Path) -> set[str]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        return {
            row["dp_id"] for row in rows
            if "".join(char for char in row["target_name"].casefold() if char.isalnum()) == "gj317"
            and row["instrument_name"].strip().casefold() == "harps"
            and row["dataproduct_type"].strip().casefold() == "spectrum"
        }


def select_manifest_products(products: list[dict], expected_ids: set[str]) -> list[dict]:
    by_id = {product["dpid"]: product for product in products}
    missing = expected_ids - by_id.keys()
    if missing:
        sample = ", ".join(sorted(missing)[:3])
        raise ValueError(f"{len(missing)} manifest products are missing locally: {sample}")
    return sorted((by_id[dpid] for dpid in expected_ids), key=lambda item: item["jd"])


def gj317_harps_paths(
    raw_dir: Path = Path("data/raw"),
    inventory: Path = Path("data/archive/gj317_harps_products.csv"),
) -> list[Path]:
    """One local file per inventoried GJ 317 HARPS spectrum; other stars are never returned."""
    local = {path.stem: path for path in raw_dir.rglob("ADP_*.fits")}
    stems = {dp_id.replace(":", "_").replace(".", "_") for dp_id in read_gj317_harps_ids(inventory)}
    missing = stems - local.keys()
    if missing:
        sample = ", ".join(sorted(missing)[:3])
        raise ValueError(f"{len(missing)} manifest products are missing locally: {sample}")
    return sorted(local[stem] for stem in stems)
