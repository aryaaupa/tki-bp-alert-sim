"""Write results/S1_Table.csv (all scenarios x rules). Usage: python3 -I src/s1_table.py <root>"""
import json, csv, sys
root = sys.argv[1]; R = json.load(open(f"{root}/results/results.json"))
with open(f"{root}/results/S1_Table.csv", "w", newline="") as f:
    rows = []
    for sc, v in R["scenarios"].items():
        for r, m in v["rules"].items():
            rows.append({"scenario": sc, "overrides": json.dumps(v["overrides"]), "rule": r, "rule_definition": R["rule_labels"][r],
                         **{"truth_" + k: x for k, x in v["truth"].items()}, **m})
    fields = list(dict.fromkeys(k for row in rows for k in row))
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
