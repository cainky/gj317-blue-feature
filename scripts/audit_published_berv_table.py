"""Reproduce the four distinct candidate rows in Fields & Goodman Table 5."""

from __future__ import annotations

import csv
from pathlib import Path

from gj317_explorer.berv_audit import audit_conversion

# Values transcribed from Fields & Goodman (2025), arXiv:2508.08628, Table 5.
PUBLISHED = (
    ("CD-31 2415", 3931.24, -15.983, 3931.03),
    ("GJ 317", 4662.77, -17.533, 4662.49),
    ("HIP 87607", 3784.09, -23.949, 3783.78),
    ("GJ 4291", 3841.74, 20.089, 3841.997),
)


def main() -> None:
    rows = []
    for target, bary_a, berv_kms, reported_a in PUBLISHED:
        result = audit_conversion(bary_a, berv_kms, reported_a)
        rows.append({
            "target": target,
            "barycentric_A_published": bary_a,
            "berv_kms_published": berv_kms,
            "observatory_A_published": reported_a,
            **result,
        })

    output = Path("reports/gj317_published_table5_berv_audit.csv")
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    for row in rows:
        print(f"{row['target']}: reported-multiply="
              f"{row['reported_minus_multiply_a']:+.4f} A; "
              f"reported-inverse={row['reported_minus_inverse_a']:+.4f} A")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
