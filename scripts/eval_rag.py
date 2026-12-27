"""Run: python -m scripts.eval_rag  (writes evaluation/rag_results.json)"""
import json
from pathlib import Path
from app.config import get_config
from app.rag import PolicyIndex
ROOT = Path(__file__).resolve().parent.parent

def run():
    cfg = get_config(); idx = PolicyIndex(cfg["DOCS_DIR"], cfg["KNOWLEDGE_FILE"])
    res = {"backend": idx.backend}
    for split, rows in json.loads((ROOT / "evaluation" / "rag_eval.json").read_text()).items():
        d = []
        for q, src, page in rows:
            h = idx.search(q)
            if src is None: d.append({"q": q, "type": "abstain", "ok": not h, "got": [(x["source"], x["page"]) for x in h[:2]]})
            else: d.append({"q": q, "type": "answer", "ok": any(x["source"] == src for x in h),
                            "page_ok": page is None or any(x["source"] == src and x["page"] == page for x in h),
                            "got": [(x["source"], x["page"]) for x in h]})
        a = [r for r in d if r["type"] == "answer"]; n = [r for r in d if r["type"] == "abstain"]
        res[split] = {"source_hit@4": f"{sum(r['ok'] for r in a)}/{len(a)}", "page_hit@4": f"{sum(r['page_ok'] for r in a)}/{len(a)}",
                      "correct_abstentions": f"{sum(r['ok'] for r in n)}/{len(n)}", "details": d}
    return res

if __name__ == "__main__":
    r = run(); (ROOT / "evaluation" / "rag_results.json").write_text(json.dumps(r, indent=1))
    print(r["backend"])
    for s in ("dev", "heldout"):
        print(s, {k: v for k, v in r[s].items() if k != "details"})
        for d in r[s]["details"]:
            if not d["ok"] or not d.get("page_ok", True): print("  MISS", d["q"], d["got"][:4])
