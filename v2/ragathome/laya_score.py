"""V2.4-i step 2 (venv with `laya`): Laya multilingual as citation-support verifier. Rule fixed a priori: a citation is
supported iff choice == 'supports'; an answer is supported iff all its citations are. USE_TF=0 required."""
import json
import sys
import time

import laya

Q = {"support": {"type": "choice", "instructions": "Does the passage support the claim? Answer using only the passage.",
                 "criteria": {"supports": "the passage states or clearly implies the claim",
                              "unsupported": "the passage does not state the claim, is about something else, or contradicts it"}}}


def run(pairs_path, out_path):
    agent = laya.load("convaiinnovations/laya-multilingual")
    data, t_tot, n = json.load(open(pairs_path)), 0.0, 0
    for a in data:
        for c in a["cits"]:
            t0 = time.time()
            r = agent.predict({"passage": c["passage"][:3000], "claim": c["claim"][:1500]}, Q)["answers"]["support"]
            t_tot += time.time() - t0; n += 1
            c["choice"] = r["choice"]; c["p"] = r.get("probabilities", r.get("probs")); c["abstain"] = r.get("abstain")
            c["supported"] = r["choice"] == "supports"
        a["all_supported"] = all(c["supported"] for c in a["cits"]) if a["cits"] else None
    def rate(v):
        s = [a for a in data if a["verdict_claude"] == v and a["cits"]]
        return [sum(a["all_supported"] for a in s), len(s)]
    summ = {"OK[supported,total]": rate("OK"), "KO[supported,total]": rate("KO"), "ambigu[supported,total]": rate("ambigu"),
            "s_per_citation": round(t_tot / max(1, n), 2), "citations": n, "unsupported": sum(not c["supported"] for a in data for c in a["cits"])}
    json.dump({"summary": summ, "rows": data}, open(out_path, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(summ))


if __name__ == "__main__":
    run(*sys.argv[1:3])
