from __future__ import annotations

import pytest

from gj317_explorer.manifest import read_gj317_harps_ids, select_manifest_products


def test_read_gj317_harps_ids_accepts_archive_name_variants(tmp_path) -> None:
    manifest = tmp_path / "products.csv"
    manifest.write_text(
        "dp_id,target_name,instrument_name,dataproduct_type\n"
        "one,GJ317,HARPS,spectrum\n"
        "two,GJ-317,HARPS,spectrum\n"
        "three,HD106290,HARPS,spectrum\n"
        "four,GJ317,ESPRESSO,spectrum\n",
        encoding="utf-8",
    )

    assert read_gj317_harps_ids(manifest) == {"one", "two"}


def test_select_manifest_products_excludes_non_target_products_and_sorts() -> None:
    products = [
        {"dpid": "ref", "jd": 2.0},
        {"dpid": "target-b", "jd": 3.0},
        {"dpid": "target-a", "jd": 1.0},
    ]

    selected = select_manifest_products(products, {"target-a", "target-b"})

    assert [product["dpid"] for product in selected] == ["target-a", "target-b"]


def test_select_manifest_products_fails_when_manifest_input_is_missing() -> None:
    with pytest.raises(ValueError, match="manifest products are missing"):
        select_manifest_products([{"dpid": "one", "jd": 1.0}], {"one", "two"})
