"""V2.4-h: post-generation NLI citation check (mDeBERTa-v3 xnli, ONNX int8, CPU). Premise = cited chunk, hypothesis = the
sentence(s) carrying [n]. A citation is 'supported' iff argmax label is entailment (rule fixed a priori, no tuning).
Answer-level: supported iff every citation is supported. Compared with the Claude verdicts (unchecked by a human)."""
import csv
import json
import os
import re
import sys
import time

os.environ["RAH_LANG_WEIGHTS"] = "fr=4"
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from . import datasets
from .answer import TOP_CHUNKS
from .citecheck import ENV, carrying
from .weighted import WeightedRrf

DIR = os.environ.get("RAH_NLI_DIR", "/home/dietpi/rag-at-home-data/nli")
ENTAIL = 0  # id2label: 0 entailment, 1 neutral, 2 contradiction


class Nli:
    def __init__(self):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 6
        self.s = ort.InferenceSession(f"{DIR}/model_quantized.onnx", so, providers=["CPUExecutionProvider"])
        self.t = Tokenizer.from_file(f"{DIR}/tokenizer.json")
        self.t.enable_truncation(max_length=512, strategy="only_first")
        self.names = [i.name for i in self.s.get_inputs()]

    def label(self, premise, hyp):
        e = self.t.encode(premise, hyp)
        feed = {"input_ids": np.array([e.ids], dtype=np.int64), "attention_mask": np.array([e.attention_mask], dtype=np.int64)}
        lg = self.s.run(None, {k: v for k, v in feed.items() if k in self.names})[0][0]
        p = np.exp(lg - lg.max()); p /= p.sum()
        return int(p.argmax()), float(p[ENTAIL])


def run(gen_path, verdict_csv, out_path):
    nli = Nli()
    gen = {json.loads(l)["id"]: json.loads(l) for l in open(gen_path)}
    verd = {r["id"]: r["verdict"] for r in csv.DictReader(open(verdict_csv, encoding="utf-8"))}
    docs, qs = datasets.load("multihop-rag", "validation", None, False)
    corpus, text = datasets.chunk_docs(docs), {q["id"]: q["text"] for q in qs}
    ret = WeightedRrf("rah_multihop_rag_all_dense_multilingual_e5_large", 1.0, env=ENV)
    rows, t_nli = [], 0.0
    for i, v in verd.items():
        g = gen[i]
        chunks = list(dict.fromkeys(ret.search(text[i], 20)))[:TOP_CHUNKS]
        assert [datasets.doc_of(c) for c in chunks] == g["context_docs"]
        body = re.sub(r"<think></think>\s*", "", g["answer"].split("\n\nSources:")[0])
        ok_all, per = True, []
        for n in g["valid_cited"]:
            hyp = re.sub(r"\[[^\]]*\]", "", " ".join(carrying(body, n))).strip()
            t0 = time.time(); lab, pe = nli.label(corpus[chunks[n - 1]], hyp); t_nli += time.time() - t0
            per.append({"n": n, "entail_prob": round(pe, 3), "supported": lab == ENTAIL})
            ok_all &= lab == ENTAIL
        rows.append({"id": i, "verdict_claude": v, "nli_all_supported": ok_all, "citations": per})
    def rate(sel):
        return [sum(r["nli_all_supported"] for r in rows if r["verdict_claude"] == sel), sum(r["verdict_claude"] == sel for r in rows)]
    summ = {"answers": len(rows), "OK[supported,total]": rate("OK"), "KO[supported,total]": rate("KO"), "ambigu[supported,total]": rate("ambigu"),
            "nli_s_per_answer": round(t_nli / max(1, len(rows)), 2),
            "citations_total": sum(len(r["citations"]) for r in rows), "citations_unsupported": sum(not c["supported"] for r in rows for c in r["citations"])}
    json.dump({"summary": summ, "rows": rows}, open(out_path, "w"), indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    run(*sys.argv[1:4])
