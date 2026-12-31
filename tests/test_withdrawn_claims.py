from __future__ import annotations

from pathlib import Path

WITHDRAWN = ("unknown.", "raw E2DS", "28.9", "weaker event residual", "Al~II", "stellar trace; the earlier")


def test_note_does_not_restate_withdrawn_claims() -> None:
    note = Path("paper/gj317_blue_feature_note.tex").read_text(encoding="utf-8")

    assert [phrase for phrase in WITHDRAWN if phrase in note] == []


def test_wrong_raw_column_mapping_stays_removed() -> None:
    assert not Path("src/gj317_explorer/raw_mapping.py").exists()
