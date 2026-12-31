"""Download the public ESO products the note uses, from the frozen inventories."""

from __future__ import annotations

import csv
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from gj317_explorer.eso import DATAPORTAL_URL, download_public_spectrum
from gj317_explorer.manifest import read_gj317_harps_ids

ARCHIVE = Path("data/archive")
EVENT_TAR_ID = "ADP.2018-04-11T01:01:47.532"


def fetch_event_tar(path: Path = Path("data/raw/harps_raw/ADP_2018-04-11T01_01_47_532.tar")) -> Path:
    """Fetch the event's ancillary TAR (extracted target and sky fibers)."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{DATAPORTAL_URL}{EVENT_TAR_ID}", timeout=300) as response:
        content = response.read()
    if content[257:262] != b"ustar":
        raise ValueError(f"ESO response for {EVENT_TAR_ID} was not a TAR file")
    path.write_bytes(content)
    return path


def reference_ids(path: Path = ARCHIVE / "gj317_harps_2018_same_night_products.csv") -> set[str]:
    with path.open(encoding="utf-8", newline="") as stream:
        return {row["dp_id"] for row in csv.DictReader(stream)}


def main() -> None:
    groups = [
        (read_gj317_harps_ids(ARCHIVE / "gj317_harps_products.csv"), Path("data/raw/harps")),
        (reference_ids(), Path("data/raw/harps_2018_same_night_references")),
    ]
    for ids, destination in groups:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda dp_id: download_public_spectrum(dp_id, destination), sorted(ids)))
        print(f"{len(ids)} spectra in {destination}")
    print(fetch_event_tar())


if __name__ == "__main__":
    main()
