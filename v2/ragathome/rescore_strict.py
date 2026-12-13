"""V2.4-a3 strict scoring of answers produced with --format strict (no judge, no manual audit).

yes/no: first word Yes/No. Entities: normalised presence (same as V2.4-a). Abstention: answer starts with
"Insufficient information". Reference = V2.4-a2 rule scores of the same tier on the same ids (free format).
"""
import json
import re

from .answer import exact
from .decision import decide
from .rescore import rule_abstained, rule_exact


def body(r):
    return (r["answer"] or "").split("\n\nSources:")[0].strip()


def abst(r):
    return body(r).lower().lstrip("\"'*[ ").startswith("insufficient information")


def strict_exact(r):
    g = r["gold"].strip().lower().rstrip(".")
    if g in ("yes", "no"):
        w = re.match(r"\W*(\w+)", body(r))
        return bool(w) and w.group(1).lower() == g
    return exact(r["gold"], body(r))


def main():
    out = {}
    for tier in ("quick", "default"):
        new = {r["id"]: r for r in json.load(open(f"results/answer/v24a3-{tier}.json"))["rows"]}
        old = {r["id"]: r for r in json.load(open(f"results/answer/v24a-{tier}.json"))["rows"] if r["id"] in new}
        ans = [i for i in new if new[i]["case"] != "null_query"]
        null = [i for i in new if new[i]["case"] == "null_query"]
        N = {i: float(strict_exact(new[i])) for i in ans}
        O = {i: float(rule_exact(old[i]["gold"], body(old[i]))) for i in ans}
        yn = [i for i in ans if new[i]["gold"].strip().lower().rstrip(".") in ("yes", "no")]
        d = decide(O, N)
        ok = [new[i] for i in new if not new[i]["failed"]]
        oldok = [old[i] for i in old if not old[i]["failed"]]
        pc = lambda v, p: sorted(v)[min(len(v) - 1, int(p / 100 * len(v)))]
        out[tier] = {
            "exact_strict_new": sum(N.values()) / len(N), "exact_rules_old": sum(O.values()) / len(O),
            "vs_old": {"verdict": d["verdict"], "mean_delta": d["mean_delta"], "ci95": d["ci95"]},
            "yesno_questions": len(yn), "yesno_first_word_is_yes_or_no": sum(bool(re.match(r"\W*(yes|no)\b", body(new[i]), re.I)) for i in yn) / max(1, len(yn)),
            "abstain_on_null": sum(abst(new[i]) for i in null) / len(null), "abstain_on_null_old_rules": sum(rule_abstained(body(old[i])) for i in null) / len(null),
            "false_refusal_answerable": sum(abst(new[i]) for i in ans) / len(ans),
            "valid_citation_rate": sum(bool(r["valid_cited"]) for r in ok) / len(ok), "valid_citation_rate_old": sum(bool(r["valid_cited"]) for r in oldok) / len(oldok),
            "total_s_p50_p95": [round(pc([r["total_s"] for r in ok], 50), 1), round(pc([r["total_s"] for r in ok], 95), 1)],
            "total_s_p50_p95_old": [round(pc([r["total_s"] for r in oldok], 50), 1), round(pc([r["total_s"] for r in oldok], 95), 1)],
            "failed": len(new) - len(ok)}
    json.dump(out, open("results/answer/v24a3-summary.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
