"""Write results/S1_Table.csv (all scenarios x rules). Usage: python3 -I src/s1_table.py <root>"""
import json, csv, sys
root = sys.argv[1]; R = json.load(open(f"{root}/results/results.json"))
with open(f"{root}/results/S1_Table.csv", "w", newline="") as f:
    w = None
    for sc, v in R["scenarios"].items():
        for r, m in v["rules"].items():
            row = {"scenario": sc, "overrides": json.dumps(v["overrides"]), "rule": r, "rule_definition": R["rule_labels"][r],
                   **{"truth_" + k: x for k, x in v["truth"].items()}, **m}
            if w is None: w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader()
            w.writerow(row)
