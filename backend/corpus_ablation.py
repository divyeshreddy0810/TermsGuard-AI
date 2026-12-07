"""Contract vs privacy F1 for each corpus configuration (hybrid retrieval, clause matching)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath("app.py")))
import app
from evaluate import precision_recall_f1, DATA

opp = json.load(open(os.path.join(app.DATA_DIR, "privacy_corpus.json")))
opp_texts = {c["text"] for c in opp["harmful"]} | {c["text"] for c in opp["protective"]}

held = json.loads((DATA / "privacy_test.json").read_text())
priv_texts = [c["text"] for c in held["harmful"]] + [c["text"] for c in held["protective"]]
priv_gold = ["non_ethical"] * len(held["harmful"]) + ["ethical"] * len(held["protective"])
contract = app.load_unfair_tos("test")
con_texts = [r["text"] for r in contract]
con_gold = ["non_ethical" if r["labels"] else "ethical" for r in contract]

full_eth, full_non = list(app.ETHICAL_CLAUSES), list(app.NON_ETHICAL_CLAUSES)

def set_corpus(keep):
    app.ETHICAL_CLAUSES[:] = [c for c in full_eth if keep(c)]
    app.NON_ETHICAL_CLAUSES[:] = [c for c in full_non if keep(c)]
    app.ethical_index = app.build_faiss_index(app.ETHICAL_CLAUSES)
    app.non_ethical_index = app.build_faiss_index(app.NON_ETHICAL_CLAUSES)
    app._bm25 = None

def f1(texts, gold):
    pred = [label for label, *_ in app.classify_clauses(texts, rag="hybrid")]
    return precision_recall_f1(gold, pred, "non_ethical")

out = {}
for name, keep in (("unfair_tos_only", lambda c: c not in opp_texts),
                   ("opp115_only", lambda c: c in opp_texts),
                   ("merged", lambda c: True)):
    set_corpus(keep)
    out[name] = {"clauses": len(app.ETHICAL_CLAUSES) + len(app.NON_ETHICAL_CLAUSES),
                 "contract": f1(con_texts, con_gold), "privacy": f1(priv_texts, priv_gold)}
    print(name, out[name], flush=True)
json.dump(out, open("eval_results/corpus_ablation.json", "w"), indent=2)
print("saved eval_results/corpus_ablation.json")
