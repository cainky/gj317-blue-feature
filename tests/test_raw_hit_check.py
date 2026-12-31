from __future__ import annotations

import csv
from pathlib import Path


def test_committed_verdicts_match_the_note() -> None:
    with Path("reports/gj317_raw_hit_check.csv").open(encoding="utf-8") as stream:
        rows = {row["label"]: row for row in csv.DictReader(stream)}

    assert rows["April 2018 event"]["verdict"] == "cosmic ray"
    assert rows["April 2018 event"]["raw_x"] == str(4095 - int(rows["April 2018 event"]["e2ds_pixel"]))
    assert rows["CD-31 2415 candidate"]["verdict"] == "cosmic ray"
    for control in ("control HIP 59341", "control GJ 4291", "control HIP 87607 5454", "control HD 127423"):
        assert rows[control]["verdict"] != "cosmic ray"
    spot, other = rows["HIP 87607 candidate"], rows["control HIP 59341"]
    assert abs(int(spot["raw_x"]) - int(other["raw_x"])) <= 1
    assert spot["trace_y"] == other["trace_y"]


def test_spot_follows_the_lamp() -> None:
    with Path("reports/gj317_lamp_spot_check.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    on = [float(r["spot_snr"]) for r in rows if r["lamp_on"] == "True"]
    off = [float(r["spot_snr"]) for r in rows if r["lamp_on"] == "False"]
    assert len(on) == 8 and min(on) > 5
    assert len(off) == 4 and max(off) < 5
