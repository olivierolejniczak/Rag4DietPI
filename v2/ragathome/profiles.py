"""V2.5 profiles: smoke (run here), nightly/release (printed commands only; launched by hand)."""
import json
import subprocess
import sys

from . import harness
from .decision import decide

SMOKE_REF = "results/smoke-baseline.json"
SMOKE_TOL = 0.005  # reproduction tolerance on mean nDCG@10 (V2.5 hypothesis)
NIGHTLY = {  # max-docs from the frozen nightly profile; split validation
    "miracl-fr": 13407, "miracl-en": 17921, "multihop-rag": None}


def gates(result, reference):
    """Gate verdicts for a result vs a reference run of the same corpus: paired non-inferiority + no lifecycle problem."""
    verdict = harness.compare(reference, result)
    return {"nondegradation": verdict, "lifecycle_ok": not result.get("lifecycle_problems"),
            "pass": verdict["verdict"] == "KEEP" and not result.get("lifecycle_problems")}


def smoke(out="results/smoke-v25.json"):
    tests = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"]).returncode
    run = harness.main(["--out", out, "--retriever", "baseline"])
    result, ref = json.load(open(out)), json.load(open(SMOKE_REF))
    g = gates(result, ref)
    g["mean_drift"] = abs(result["means"]["ndcg10"] - ref["means"]["ndcg10"])
    g["pass"] = g["pass"] and g["mean_drift"] <= SMOKE_TOL and tests == 0 and run == 0
    g["tests_rc"] = tests
    print(json.dumps(g, indent=1))
    return 0 if g["pass"] else 1


def commands(profile):
    base = "python -m ragathome.harness --retriever baseline --dense-model intfloat/multilingual-e5-large --dense-weight 1 --reuse-index"
    split = "validation" if profile == "nightly" else "test --allow-final-test"  # release: Olivier's approval, once
    docs = lambda n: f" --max-docs {n}" if n and profile == "nightly" else ""
    return [f"RAH_LANG_WEIGHTS=fr=4 {base} --dataset {d}{docs(n)} --split {split} --out results/{profile}/v25-{d}.json"
            for d, n in NIGHTLY.items()]


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if p == "smoke":
        sys.exit(smoke())
    print("\n".join(commands(p)))
