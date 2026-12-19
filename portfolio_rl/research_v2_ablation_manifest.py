"""Write the pre-registered research-v2 ablation manifest."""
from __future__ import annotations

import json
from dataclasses import asdict

import pandas as pd

from config import RESULTS_DIR, TABLE_DIR, ensure_dirs
from research_v2 import research_v2_ablation_configs


def main() -> None:
    ensure_dirs()
    rows = []
    for name, cfg in research_v2_ablation_configs().items():
        row = {"Ablation": name, **asdict(cfg)}
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(TABLE_DIR / "research_v2_ablation_manifest.csv", index=False)
    (RESULTS_DIR / "research_v2_ablation_manifest.json").write_text(
        json.dumps({row["Ablation"]: {k: v for k, v in row.items() if k != "Ablation"} for row in rows}, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {len(rows)} research-v2 ablation configurations.")


if __name__ == "__main__":
    main()
