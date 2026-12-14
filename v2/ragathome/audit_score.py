"""V2.5: rate of verifiable citations from the manually filled results/audit/citations-sample.csv.

verdict column: OK / KO / ambigu (blank rows are skipped). Rate = OK / (OK + KO); ambiguous reported apart.
Per-response unit: a response counts OK only if it has a citation and its verdict is OK. Wilson 95 % interval."""
import csv
import json
import math
import sys

GATE = 0.95


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def score(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    v = [(r["verdict"].strip().lower(), r["cited"] not in ("", "[]")) for r in rows if r["verdict"].strip()]
    ok = sum(x == "ok" for x, _ in v)
    ko = sum(x == "ko" for x, _ in v)
    amb = sum(x.startswith("ambig") for x, _ in v)
    uncited = sum(not c for _, c in v)
    n = ok + ko
    out = {"rows": len(rows), "judged": len(v), "ok": ok, "ko": ko, "ambiguous": amb, "judged_without_citation": uncited,
           "verifiable_rate": round(ok / n, 4) if n else None, "wilson95": wilson(ok, n)}
    out["gate_95"] = ("PASS" if out["wilson95"] and out["wilson95"][0] >= GATE else
                      "FAIL" if out["wilson95"] and out["wilson95"][1] < GATE else "INCONCLUSIVE") if n else "NOT JUDGED"
    return out


if __name__ == "__main__":
    print(json.dumps(score(sys.argv[1] if len(sys.argv) > 1 else "results/audit/citations-sample.csv"), indent=1))
