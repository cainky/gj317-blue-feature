from __future__ import annotations

from pathlib import Path

import pytest

from gj317_explorer.manifest import gj317_harps_paths


def test_gj317_harps_paths_skips_other_stars_and_requires_every_product(tmp_path) -> None:
    inventory = tmp_path / "products.csv"
    inventory.write_text(
        "dp_id,target_name,instrument_name,dataproduct_type\n"
        "ADP.2018-04-11T01:01:47.531,GJ317,HARPS,spectrum\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing"):
        gj317_harps_paths(tmp_path, inventory)
    target = tmp_path / "ADP_2018-04-11T01_01_47_531.fits"
    target.touch()
    (tmp_path / "ADP_2018-04-11T01_00_00_000.fits").touch()

    assert gj317_harps_paths(tmp_path, inventory) == [target]


def test_no_script_reads_spectra_without_the_inventory() -> None:
    offenders = [
        path.name
        for path in Path("scripts").rglob("*.py")
        if "ADP_*.fits" in (text := path.read_text(encoding="utf-8"))
        and "read_gj317_harps_ids" not in text
    ]
    assert offenders == []
