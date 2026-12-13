"""V2.4-a2: re-score the stored V2.4-a answers (no regeneration) with (1) a rule extractor, (2) a local LLM judge.

Judge = rag-default (Qwen2.5-3B, temperature 0), sees question + reference answer + candidate answer only (no context).
It is one of the evaluated models: results are reported per method and never merged.
"""
import json
import os
import re
import sys
from collections import defaultdict

from .baseline import LIB_DIR
from .decision import decide

ABSTAIN = re.compile(r"\b(insufficient|no (specific |relevant )?(mention|information|evidence|details?)|"
                     r"(does|do|did|is|are|was|were|can|could)(n't| not) (mention|provide|contain|include|indicate|specify|appear|"
                     r"say|state|find|determine|answer|have|offer)|cannot (be )?(determine|answer|find)|unable to|"
                     r"not (enough|sufficient)|there is no|not possible to)\b", re.I)
NEG = re.compile(r"\b(no|not|never|neither|nor|differ(s|ent)?|contradict\w*|inconsistent|unlike|opposite)\b|n't", re.I)
YN = re.compile(r"\b(yes|no)\b", re.I)


def head(text, n=2):
    return " ".join(re.split(r"(?<=[.!?])\s+", (text or "").strip())[:n])


def rule_abstained(body):
    return bool(ABSTAIN.search(head(body)))


def rule_exact(gold, body):
    g = gold.strip().lower().rstrip(".")
    h = head(body)
    if g in ("yes", "no"):
        if rule_abstained(body):
            return False
        m = YN.search(h)
        pred = m.group(1).lower() if m else ("no" if NEG.search(h) else "yes")
        return pred == g
    from .answer import exact
    return exact(gold, body)


PROMPT = """You grade an answer to a question. You only compare the candidate answer with the reference answer.

Question: {q}
Reference answer: {gold}
Candidate answer: {ans}

Reply with exactly one word:
MATCH if the candidate's final answer agrees with the reference answer;
NO_MATCH if it disagrees or does not answer the question;
ABSTAIN if the candidate says the information is missing or that it cannot answer."""


def main(argv=None):
    os.environ.update(LLM_TIMEOUT_DEFAULT="300")
    sys.path.insert(0, LIB_DIR)
    from llm_helper import llm_generate
    from . import datasets
    limit = int(argv[0]) if argv else None
    qtext = {q["id"]: q["text"] for q in datasets.load("multihop-rag", "validation", None, False)[1]}
    out, path = {}, "results/answer/v24a2-judge.jsonl"
    done = {(j["tier"], j["id"]): j for j in map(json.loads, open(path))} if os.path.exists(path) else {}
    with open(path, "a", encoding="utf-8") as f:
        for tier in ("quick", "default", "deep"):
            rows = [r for r in json.load(open(f"results/answer/v24a-{tier}.json"))["rows"] if r["dataset"] == "multihop-rag"]
            rows = rows[:limit] if limit else rows
            for r in rows:
                key = (tier, r["id"])
                if key not in done:
                    body = (r["answer"] or "").split("\n\nSources:")[0][:1200]
                    v = (llm_generate(PROMPT.format(q=qtext[r["id"]], gold=r["gold"], ans=body), 6, temperature=0.0,
                                      model_override="rag-default") or "").strip().upper()
                    verdict = "NO_MATCH" if v.startswith("NO") else "MATCH" if v.startswith("MATCH") else "ABSTAIN" if v.startswith("ABST") else "UNPARSED"
                    done[key] = {"tier": tier, "id": r["id"], "verdict": verdict, "raw": v}
                    f.write(json.dumps(done[key]) + "\n"); f.flush()
            out[tier] = rows
    summary, per = {}, {}
    for tier, rows in out.items():
        ans = [r for r in rows if r["case"] != "null_query"]
        null = [r for r in rows if r["case"] == "null_query"]
        body = lambda r: (r["answer"] or "").split("\n\nSources:")[0]
        J = lambda r: done[(tier, r["id"])]["verdict"]
        R = {r["id"]: float(rule_exact(r["gold"], body(r))) for r in ans}
        Jx = {r["id"]: float(J(r) == "MATCH") for r in ans}
        per[tier] = {"rule": R, "judge": Jx}
        bycase = defaultdict(lambda: [0, 0, 0])
        for r in ans:
            c = bycase[r["case"]]; c[0] += 1; c[1] += R[r["id"]] == Jx[r["id"]]; c[2] += R[r["id"]]
        summary[tier] = {"n_answerable": len(ans), "rule_exact": sum(R.values()) / len(ans), "judge_exact": sum(Jx.values()) / len(ans),
                         "agreement": sum(R[i] == Jx[i] for i in R) / len(R),
                         "agreement_by_case": {k: round(v[1] / v[0], 2) for k, v in bycase.items()},
                         "rule_exact_by_case": {k: round(v[2] / v[0], 2) for k, v in bycase.items()},
                         "judge_exact_by_case": {c: round(sum(Jx[r["id"]] for r in ans if r["case"] == c) / sum(1 for r in ans if r["case"] == c), 2) for c in bycase},
                         "abstain_on_null": {"v24a_rule": sum(r["abstained"] for r in null) / len(null),
                                             "rule": sum(rule_abstained(body(r)) for r in null) / len(null),
                                             "judge": sum(J(r) == "ABSTAIN" for r in null) / len(null)},
                         "false_refusal_answerable": {"v24a_rule": sum(r["abstained"] for r in ans) / len(ans),
                                                      "rule": sum(rule_abstained(body(r)) for r in ans) / len(ans),
                                                      "judge": sum(J(r) == "ABSTAIN" for r in ans) / len(ans)},
                         "unparsed": sum(done[(tier, r["id"])]["verdict"] == "UNPARSED" for r in rows)}
    for m in ("rule", "judge"):
        for t in ("quick", "deep"):
            d = decide(per["default"][m], per[t][m])
            summary.setdefault("vs_default", {})[f"{m}:{t}"] = {"verdict": d["verdict"], "mean_delta": d["mean_delta"], "ci95": d["ci95"]}
    json.dump(summary, open("results/answer/v24a2-summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
