from __future__ import annotations

from pathlib import Path


def test_code_is_licensed_agpl_v3() -> None:
    assert "GNU AFFERO GENERAL PUBLIC LICENSE" in Path("LICENSE").read_text(encoding="utf-8")
    assert 'license = "AGPL-3.0-or-later"' in Path("pyproject.toml").read_text(encoding="utf-8")
    assert "MIT license" not in Path("README.md").read_text(encoding="utf-8")
