"""Access public HARPS data products from the ESO Science Archive."""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path

CANDIDATE_DPID = "ADP.2018-04-11T01:01:47.531"
DATAPORTAL_URL = "https://dataportal.eso.org/dataPortal/file/"
_DPID_PATTERN = re.compile(r"ADP\.\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}\Z")


def download_public_spectrum(dp_id: str = CANDIDATE_DPID, output_dir: Path = Path("data/raw")) -> Path:
    """Download one public ESO processed spectrum by its archive product ID."""
    if not _DPID_PATTERN.fullmatch(dp_id):
        raise ValueError(f"Not a supported ESO ADP product ID: {dp_id}")

    output_dir.mkdir(parents=True, exist_ok=True)
    safe_id = dp_id.replace(":", "_").replace(".", "_")
    output = output_dir / f"{safe_id}.fits"
    if output.exists():
        return output

    request = urllib.request.Request(
        f"{DATAPORTAL_URL}{dp_id}",
        headers={"User-Agent": "gj317-signal-lab/0.2 (reproducible research)"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        content = response.read()
    if not content.startswith(b"SIMPLE  ="):
        raise ValueError(f"ESO response for {dp_id} was not a FITS file")
    output.write_bytes(content)
    return output
