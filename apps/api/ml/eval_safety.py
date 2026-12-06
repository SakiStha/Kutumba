"""Check the safety rules once against phrases written without seeing them."""

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
API = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent
sys.path.insert(0, str(API / "app" / "ai" / "services"))
import local_predictor as lp  # noqa: E402

with (HERE / "safety_test.csv").open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
results = [(r, lp.predict(r["text"])) for r in rows]
print("type              rows  keyword rule  safety flag  priority URGENT")
for kind in ["self_harm", "intruder", "gas_electric", "threat_violence", "privacy_bullying", "harmless"]:
    group = [p for r, p in results if r["type"] == kind]
    print(f"{kind:17} {len(group):>4} {sum(bool(p.safety_matches) for p in group):>13}"
          f" {sum(p.needs_urgent_review for p in group):>12} {sum(p.priority == 'URGENT' for p in group):>16}")
print("\nSafety cases with NO safety flag:")
for r, p in results:
    if r["type"] != "harmless" and not p.needs_urgent_review:
        print(f"  [{r['type']}, {p.priority}] {r['text']}")
